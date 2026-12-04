"""darts LSTM / TFT global models with 1-week-ahead rolling prediction."""
from __future__ import annotations

import logging
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from app.forecasting import KEYS

FUT_COVS = ["checkout_price", "base_price", "discount", "emailer_for_promotion",
            "homepage_featured", "is_listed", "woy_sin", "woy_cos"]
PROMO_COVS = ["price_change", "rel_price", "cat_promo_share"]  # see forecasting.add_promo_features
STATIC_CAT = ["center_type", "city_code", "region_code", "category", "cuisine"]
STATIC_NUM = ["op_area"]
STATIC_COVS = STATIC_CAT + STATIC_NUM

DEFAULT_CFG = {
    "input_chunk_length": 26,
    "hidden": 64,              # LSTM hidden_dim / TFT hidden_size (TFT uses hidden // 2)
    "layers": 2,
    "dropout": 0.1,
    "batch_size": 2048,
    "lr": 1e-3,
    "max_epochs": 60,
    "patience": 5,
    "seed": 42,
    "accelerator": "auto",
    "loss": "l1",              # l1 on raw orders == what WMAPE measures
    # "series_mean": divide each series by its own mean (train weeks) and weight the loss by that
    # mean -> same objective as L1 on raw orders (= WMAPE) but every series is on a similar scale.
    # "none": raw orders, one global scaler. "log1p": log orders (round 1).
    "target_transform": "series_mean",
    "weight_by_volume": True,
    "max_samples_per_ts": 52,  # most recent training windows per series (speed)
    "progress": False,
    "promo_features": True,    # add PROMO_COVS to the future covariates
    "bias_correct": True,      # scale forecasts by a factor chosen on validation (see pipeline)
}

warnings.filterwarnings("ignore", ".*does not have many workers.*")
warnings.filterwarnings("ignore", ".*GPU available but not used.*")
warnings.filterwarnings("ignore", ".*fork_rng.*")
warnings.filterwarnings("ignore", ".*LeafSpec.*")
warnings.filterwarnings("ignore", ".*pin_memory.*")
warnings.filterwarnings("ignore", ".*Trainer will use only 1 of.*")


def _quiet():
    """Lightning resets its logger levels on import, so silence them after importing."""
    for name in ("pytorch_lightning", "lightning", "lightning.pytorch", "lightning_fabric",
                 "pytorch_lightning.utilities.rank_zero", "lightning.pytorch.utilities.rank_zero",
                 "pytorch_lightning.accelerators.cuda", "darts"):
        logging.getLogger(name).setLevel(logging.ERROR)


def _history_callback(rows: list):
    """Lightning callback that appends one dict per epoch to `rows`:
    epoch, train_loss (batch-size weighted mean over the epoch), val_loss, seconds since fit start."""
    import time as _t

    from pytorch_lightning.callbacks import Callback

    class History(Callback):
        cs461_history = True  # removed again before save(): a local class can't be pickled

        def on_train_start(self, trainer, pl_module):
            self.t0 = _t.time()

        def on_train_epoch_start(self, trainer, pl_module):
            self.sum, self.n = 0.0, 0

        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            bs = getattr(getattr(batch, "past_target", None), "shape", [1])[0]
            self.sum += float(loss.detach()) * bs
            self.n += bs

        def on_train_epoch_end(self, trainer, pl_module):
            val = trainer.callback_metrics.get("val_loss")
            rows.append({"epoch": len(rows) + 1, "train_loss": self.sum / max(self.n, 1),
                         "val_loss": float(val) if val is not None else float("nan"),
                         "seconds": _t.time() - self.t0})

    return History()


def _cat_str(v) -> str:
    if isinstance(v, (int, float, np.integer, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def _to_series(panel: pd.DataFrame, end_week: int, cov_end_week: int, min_len: int,
               transform: str = "none", fut_covs: list[str] | None = None):
    """Build (keys, target list, cov list).

    target covers weeks up to `end_week`, covariates up to `cov_end_week`.
    Series are left-padded (num_orders 0, is_listed 0, first known price) to a common start so that
    each target has at least `min_len` points.
    """
    from darts import TimeSeries

    fut_covs = fut_covs or FUT_COVS
    p = panel[panel["week"] <= cov_end_week].copy()
    for col in STATIC_CAT:  # 500 and 500.0 (after a merge with missing values) must match
        p[col] = p[col].map(_cat_str)
    start = min(int(p["week"].min()), end_week - min_len + 1)
    first = p.groupby(KEYS)["week"].transform("min")
    heads = p[(p["week"] == first) & (p["week"] > start)]
    if len(heads):
        n = (heads["week"] - start).to_numpy()
        pad = heads.loc[heads.index.repeat(n)].copy()
        pad["week"] = np.concatenate([np.arange(start, w) for w in heads["week"].to_numpy()])
        pad = pad.assign(num_orders=0.0, is_listed=0, emailer_for_promotion=0, homepage_featured=0,
                         **{c: 0.0 for c in ("price_change", "cat_promo_share") if c in pad})
        p = pd.concat([p, pad], ignore_index=True)
    woy = 2 * np.pi * (p["week"] % 52) / 52
    p["woy_sin"], p["woy_cos"] = np.sin(woy), np.cos(woy)
    p = p.sort_values(KEYS + ["week"]).reset_index(drop=True)
    y = p["num_orders"].fillna(0).clip(lower=0).astype(float)
    p["y"] = (np.log1p(y) if transform == "log1p" else y).astype("float32")
    p[fut_covs] = p[fut_covs].astype("float32")

    ts = TimeSeries.from_group_dataframe(p, group_cols=KEYS, time_col="week",
                                         value_cols=["y"] + fut_covs,
                                         static_cols=STATIC_COVS)
    keys = [tuple(int(v) for v in s.static_covariates[KEYS].iloc[0]) for s in ts]
    target = [s["y"].drop_after(end_week + 1) if s.end_time() > end_week else s["y"] for s in ts]
    target = [t.with_static_covariates(t.static_covariates.drop(columns=KEYS)) for t in target]
    covs = [s[fut_covs].with_static_covariates(None) for s in ts]
    return keys, target, covs


def _upto(s, week: int):
    """Series truncated to end at `week` (unchanged if it already ends earlier)."""
    return s.drop_after(week + 1) if s.end_time() > week else s


class Forecaster:
    def __init__(self, kind: str, cfg: dict | None = None):
        if kind not in ("lstm", "tft"):
            raise ValueError(kind)
        self.kind = kind
        self.cfg = {**DEFAULT_CFG, **(cfg or {})}
        self.model = None
        self.y_scaler = self.cov_scaler = self.static_tf = None
        self.train_keys: set[tuple] = set()
        self.cat_sizes: dict = {}
        self.series_scale: dict[tuple, float] = {}
        self.history: list[dict] = []    # per-epoch losses, filled by fit()
        self.loss_scale: dict = {}       # mean weighted target of each split: loss / scale ~ WMAPE
        self.bias_factor: float = 1.0    # multiplies every forecast; set from validation by the pipeline

    @property
    def fut_covs(self) -> list[str]:
        return FUT_COVS + (PROMO_COVS if self.cfg.get("promo_features") else [])

    # ------------------------------------------------------------ model
    def _build(self, with_val: bool):
        import torch
        from darts.models import RNNModel, TFTModel
        from pytorch_lightning.callbacks import EarlyStopping
        _quiet()

        c = self.cfg
        callbacks = [EarlyStopping("val_loss", patience=c["patience"], mode="min")] if with_val else []
        if with_val:
            self.history = []
            callbacks.append(_history_callback(self.history))
        trainer = {"accelerator": c["accelerator"], "devices": 1, "callbacks": callbacks,
                   "enable_progress_bar": c["progress"], "enable_model_summary": False,
                   "logger": False}
        loss = torch.nn.L1Loss() if c["loss"] == "l1" else torch.nn.MSELoss()
        common = dict(input_chunk_length=c["input_chunk_length"], batch_size=c["batch_size"],
                      n_epochs=c["max_epochs"], optimizer_kwargs={"lr": c["lr"]},
                      random_state=c["seed"], pl_trainer_kwargs=trainer, save_checkpoints=False,
                      loss_fn=loss)
        if self.kind == "lstm":
            return RNNModel(model="LSTM", hidden_dim=c["hidden"], n_rnn_layers=c["layers"],
                            dropout=c["dropout"], training_length=c["input_chunk_length"] + 1,
                            output_chunk_length=1, **common)
        emb = {col: (n, min(16, (n + 1) // 2 + 1)) for col, n in self.cat_sizes.items()}
        return TFTModel(output_chunk_length=1, hidden_size=max(8, c["hidden"] // 2),
                        lstm_layers=1, num_attention_heads=4, dropout=c["dropout"],
                        add_relative_index=False, use_static_covariates=True,
                        categorical_embedding_sizes=emb, likelihood=None, **common)

    def _prep_static(self, target, fit=False):
        if self.kind != "tft":
            return [t.with_static_covariates(None) for t in target]
        if fit:
            from darts.dataprocessing.transformers import StaticCovariatesTransformer
            self.static_tf = StaticCovariatesTransformer(cols_cat=STATIC_CAT, cols_num=STATIC_NUM)
            out = self.static_tf.fit_transform(target)
            sc = pd.concat([t.static_covariates for t in target])
            self.cat_sizes = {col: int(sc[col].nunique()) for col in STATIC_CAT}
            return out
        return self.static_tf.transform(target)

    def _series(self, panel, end_week, cov_end_week, min_len):
        tr = self.cfg["target_transform"]
        if self.cfg.get("promo_features") and "price_change" not in panel:
            from app.forecasting import add_promo_features
            panel = add_promo_features(panel)
        return _to_series(panel, end_week, cov_end_week, min_len, "log1p" if tr == "log1p" else "none",
                          self.fut_covs)

    @property
    def _per_series(self) -> bool:
        return self.cfg["target_transform"] == "series_mean"

    def _fit_series_scale(self, panel, keys, train_end, val_end):
        listed = panel[panel["is_listed"] == 1]
        tr = listed[listed["week"] <= train_end].groupby(KEYS)["num_orders"].mean()
        va = listed[listed["week"] <= val_end].groupby(KEYS)["num_orders"].mean()
        g = float(tr.mean()) if len(tr) else 1.0
        self.series_scale = {k: max(float(tr.get(k, va.get(k, g))), 1.0) for k in keys}

    def _scale_in(self, keys, target):
        if self._per_series:
            return [t / self.series_scale[k] for k, t in zip(keys, target)]
        return self.y_scaler.transform(target)

    # ------------------------------------------------------------ fit
    def fit(self, panel: pd.DataFrame, train_end: int, val_end: int) -> "Forecaster":
        from darts.dataprocessing.transformers import Scaler

        icl = self.cfg["input_chunk_length"]
        keys, target, covs = self._series(panel, end_week=val_end, cov_end_week=val_end, min_len=icl + 2)
        self.train_keys = set(keys)
        if self._per_series:
            self._fit_series_scale(panel, keys, train_end, val_end)
        else:
            self.y_scaler = Scaler(global_fit=True).fit([t.drop_after(train_end + 1) for t in target])
        self.cov_scaler = Scaler(global_fit=True).fit([c.drop_after(train_end + 1) for c in covs])
        tgt = self._prep_static(self._scale_in(keys, target), fit=True)
        cov = self.cov_scaler.transform(covs)

        tr = [t.drop_after(train_end + 1) for t in tgt]
        va = [t.slice(train_end + 1 - icl, val_end) for t in tgt]
        weights = {}
        if self._per_series and self.cfg["weight_by_volume"]:
            from darts import TimeSeries
            mean_scale = float(np.mean(list(self.series_scale.values())))

            def w(k, t):
                return TimeSeries.from_times_and_values(
                    t.time_index, np.full(len(t), self.series_scale[k] / mean_scale, dtype="float32"))
            weights = {"sample_weight": [w(k, t) for k, t in zip(keys, tr)],
                       "val_sample_weight": [w(k, t) for k, t in zip(keys, va)]}
        # L1 loss (weighted by series volume) = mean|error| / mean scale, so dividing it by the mean
        # weighted target of the same weeks gives an approximate WMAPE for the learning curves.
        self.loss_scale = {}
        if self.cfg["loss"] == "l1" and self.cfg["target_transform"] != "log1p":
            weighted = bool(weights)
            ms = float(np.mean(list(self.series_scale.values()))) if weighted else 1.0

            def denom(series, first_week):
                tot = cnt = 0.0
                for k, t in zip(keys, series):
                    v = t.values()[:, 0][np.asarray(t.time_index) >= first_week]
                    tot += float(v.sum()) * (self.series_scale[k] / ms if weighted else 1.0)
                    cnt += len(v)
                return tot / max(cnt, 1)
            self.loss_scale = {"train": denom(tr, train_end + 1 - self.cfg["max_samples_per_ts"]),
                               "val": denom(va, train_end + 1)}
        self.model = self._build(with_val=True)
        self.model.fit(tr, future_covariates=cov, val_series=va, val_future_covariates=cov,
                       max_samples_per_ts=self.cfg["max_samples_per_ts"],
                       verbose=self.cfg["progress"], dataloader_kwargs={"num_workers": 0}, **weights)
        self._drop_history_callback()
        return self

    def history_frame(self) -> pd.DataFrame:
        """Per-epoch learning curve: losses, approx. WMAPE (%) and accuracy = 100 - WMAPE."""
        h = pd.DataFrame(self.history)
        for split in ("train", "val"):
            if split in self.loss_scale and len(h):
                h[f"{split}_wmape"] = h[f"{split}_loss"] / self.loss_scale[split] * 100
                h[f"{split}_accuracy"] = 100 - h[f"{split}_wmape"]
        return h

    def _drop_history_callback(self):
        lists = [self.model.trainer_params.get("callbacks", []),
                 (getattr(self.model, "_model_params", {}).get("pl_trainer_kwargs") or {}).get("callbacks", [])]
        for cbs in lists:
            cbs[:] = [cb for cb in cbs if not getattr(cb, "cs461_history", False)]

    # ------------------------------------------------------------ predict
    def predict_rolling(self, panel: pd.DataFrame, weeks) -> pd.DataFrame:
        """For each week t: use actual orders up to t-1 and covariates up to t, predict t.
        Series not seen during training are omitted (caller applies the MA fallback)."""
        _quiet()
        weeks = sorted(int(w) for w in weeks)
        icl = self.cfg["input_chunk_length"]
        last = weeks[-1]
        # build all series once; truncate per week (target < t, covariates <= t)
        keys, target, covs = self._series(panel, end_week=last, cov_end_week=last,
                                          min_len=last - weeks[0] + icl + 1)
        known = [i for i, k in enumerate(keys) if k in self.train_keys]
        if not known:
            return pd.DataFrame(columns=["week", "center_id", "meal_id", "pred"])
        tgt_all = self._prep_static(self._scale_in([keys[i] for i in known], [target[i] for i in known]))
        cov_all = self.cov_scaler.transform([covs[i] for i in known])
        out = []
        for t in weeks:
            idx = [j for j, i in enumerate(known) if covs[i].end_time() >= t]
            if not idx:
                continue
            tgt = [_upto(tgt_all[j], t - 1) for j in idx]
            cov = [_upto(cov_all[j], t) for j in idx]
            preds = self.model.predict(n=1, series=tgt, future_covariates=cov, verbose=False,
                                       batch_size=4096, dataloader_kwargs={"num_workers": 0})
            vals = np.array([float(p.values()[0, 0]) for p in preds])
            if self._per_series:
                vals = vals * np.array([self.series_scale[keys[known[j]]] for j in idx])
            else:
                vals = np.array([float(p.values()[0, 0])
                                 for p in self.y_scaler.inverse_transform(preds)])
            if self.cfg["target_transform"] == "log1p":
                vals = np.expm1(vals)
            vals = vals * self.bias_factor
            out.append(pd.DataFrame({"week": t,
                                     "center_id": [keys[known[j]][0] for j in idx],
                                     "meal_id": [keys[known[j]][1] for j in idx],
                                     "pred": np.clip(vals, 0, None)}))
        if not out:
            return pd.DataFrame(columns=["week", "center_id", "meal_id", "pred"])
        return pd.concat(out, ignore_index=True)

    # ------------------------------------------------------------ io
    def save(self, path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path / "model.pt"))
        with open(path / "meta.pkl", "wb") as f:
            pickle.dump({"kind": self.kind, "cfg": self.cfg, "y_scaler": self.y_scaler,
                         "cov_scaler": self.cov_scaler, "static_tf": self.static_tf,
                         "train_keys": self.train_keys, "cat_sizes": self.cat_sizes,
                         "series_scale": self.series_scale, "bias_factor": self.bias_factor}, f)
        if self.history:
            self.history_frame().to_csv(path / "history.csv", index=False)

    @classmethod
    def load(cls, path) -> "Forecaster":
        from darts.models import RNNModel, TFTModel

        path = Path(path)
        with open(path / "meta.pkl", "rb") as f:
            meta = pickle.load(f)
        # models trained before these options existed used log1p + MSE
        # ... and without the promo features / bias correction
        cfg = {"target_transform": "log1p", "loss": "mse", "promo_features": False, "bias_correct": False,
               **meta["cfg"]}
        obj = cls(meta["kind"], cfg)
        obj.y_scaler, obj.cov_scaler = meta["y_scaler"], meta["cov_scaler"]
        obj.static_tf, obj.train_keys = meta["static_tf"], meta["train_keys"]
        obj.cat_sizes = meta.get("cat_sizes", {})
        obj.series_scale = meta.get("series_scale", {})
        obj.bias_factor = float(meta.get("bias_factor", 1.0))
        model_cls = RNNModel if obj.kind == "lstm" else TFTModel
        _quiet()
        obj.model = model_cls.load(str(path / "model.pt"), map_location="cpu")
        obj.model.to_cpu()
        return obj
