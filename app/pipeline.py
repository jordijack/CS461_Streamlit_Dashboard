"""End-to-end training + evaluation. Used by scripts/run_pipeline.py and the Kaggle notebook."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.forecasting import (KEYS, all_metrics, build_panel, business_sim, calibrate_factor, load_raw,
                             ma_rolling_forecast, wmape, wmape_levels)
from app.models import Forecaster
from app.recipes import ingredient_waste, make_sample_recipes

MA_KS = [1, 2, 3, 4, 6, 8, 12]
MODELS = ["ma", "lstm", "tft", "ens"]
MODEL_NAMES = {"lstm": "LSTM", "tft": "TFT", "ens": "LSTM+TFT"}


def model_name(m: str, metrics: dict | None = None) -> str:
    if m == "ma":
        return f"MA(k={metrics['ma_k']})" if metrics else "MA"
    return MODEL_NAMES.get(m, m.upper())


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def limit_series(train: pd.DataFrame, n: int | None, seed: int = 42) -> pd.DataFrame:
    if not n:
        return train
    keys = train[KEYS].drop_duplicates().sample(n=n, random_state=seed)
    return train.merge(keys, on=KEYS)


def best_scale(actual, pred, grid=np.round(np.arange(0.85, 1.151, 0.01), 2)) -> float:
    """Factor in `grid` that minimises WMAPE of factor x pred (validation). Fixes a systematic
    over/under-forecast without leaving the range of small corrections."""
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    return float(min(grid, key=lambda g: (wmape(a, g * p), abs(g - 1))))


def best_ens_weight(actual, p_lstm, p_tft, grid=np.round(np.arange(0, 1.001, 0.05), 2)) -> float:
    """LSTM weight w of w*LSTM + (1-w)*TFT with the lowest validation WMAPE (ties -> closest to 0.5)."""
    a, l, t = (np.asarray(x, float) for x in (actual, p_lstm, p_tft))
    return float(min(grid, key=lambda w: (wmape(a, w * l + (1 - w) * t), abs(w - 0.5))))


def select_ma_k(train: pd.DataFrame, val_weeks: list[int]) -> tuple[int, pd.DataFrame]:
    val = train[train.week.isin(val_weeks)][["week"] + KEYS + ["num_orders"]]
    rows = []
    for k in MA_KS:
        p = val.merge(ma_rolling_forecast(train, val_weeks, k), on=["week"] + KEYS)
        rows.append({"k": k, **all_metrics(p.num_orders, p.pred)})
    curve = pd.DataFrame(rows)
    return int(curve.sort_values("WMAPE").iloc[0]["k"]), curve


def run(data_dir: str, out_dir: str = "artifacts", limit: int | None = None,
        max_epochs: int = 30, cfg: dict | None = None, horizon_weeks: int = 10) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train, meal, center = load_raw(data_dir)
    train = limit_series(train, limit)
    test_end = int(train.week.max())
    val_end, train_end = test_end - horizon_weeks, test_end - 2 * horizon_weeks
    val_weeks = list(range(train_end + 1, val_end + 1))
    test_weeks = list(range(val_end + 1, test_end + 1))
    _log(f"{train[KEYS].drop_duplicates().shape[0]} series, train<= {train_end}, "
         f"val {val_weeks[0]}-{val_weeks[-1]}, test {test_weeks[0]}-{test_weeks[-1]}")

    # ---- baseline
    best_k, k_curve = select_ma_k(train, val_weeks)
    _log(f"MA best k = {best_k}")
    test = train[train.week.isin(test_weeks)][["week"] + KEYS + ["num_orders"]].rename(
        columns={"num_orders": "actual"})
    res = test.merge(ma_rolling_forecast(train, test_weeks, best_k).rename(columns={"pred": "pred_ma"}),
                     on=["week"] + KEYS, how="left")
    val = train[train.week.isin(val_weeks)][["week"] + KEYS + ["num_orders"]].rename(
        columns={"num_orders": "actual"})
    vres = val.merge(ma_rolling_forecast(train, val_weeks, best_k).rename(columns={"pred": "pred_ma"}),
                     on=["week"] + KEYS, how="left")

    # ---- deep learning models
    panel = build_panel(train, meal, center)
    cfg = {**(cfg or {}), "max_epochs": max_epochs}
    history, training = {}, {}
    for kind in ["lstm", "tft"]:
        t0 = time.time()
        _log(f"training {kind.upper()} ...")
        f = Forecaster(kind, cfg).fit(panel, train_end=train_end, val_end=val_end)
        history[kind] = f.history_frame()
        fit_s = time.time() - t0
        col = f"pred_{kind}"
        # validation first: the bias factor is chosen there, then applied to the test forecasts
        pv = f.predict_rolling(panel, val_weeks)
        vres[col] = vres.merge(pv, on=["week"] + KEYS, how="left")["pred"].values
        if f.cfg.get("bias_correct"):
            seen = vres[col].notna()
            f.bias_factor = best_scale(vres.actual[seen], vres[col][seen])
            vres[col] = vres[col] * f.bias_factor
            _log(f"{kind.upper()}: bias factor {f.bias_factor:.2f} (fit on validation)")
        vres[col] = vres[col].fillna(vres["pred_ma"])  # unseen series -> MA fallback
        f.save(out / kind)
        p = f.predict_rolling(panel, test_weeks)
        res[col] = res.merge(p, on=["week"] + KEYS, how="left")["pred"].values
        res[col] = res[col].fillna(res["pred_ma"])
        h = history[kind]
        training[kind] = {"epochs": int(len(h)), "seconds_fit": round(fit_s, 1),
                          "seconds_total": round(time.time() - t0, 1),
                          "best_epoch": int(h.val_loss.idxmin()) + 1 if len(h) else None,
                          "best_val_loss": float(h.val_loss.min()) if len(h) else None,
                          "bias_factor": f.bias_factor}
        _log(f"{kind.upper()} done in {time.time() - t0:.0f}s, "
             f"test WMAPE {wmape(res.actual, res[col]) * 100:.2f}%")

    # ---- ensemble: weighted average of LSTM and TFT, weight chosen on validation
    ens_w = best_ens_weight(vres.actual, vres.pred_lstm, vres.pred_tft)
    for frame in (res, vres):
        frame["pred_ens"] = ens_w * frame["pred_lstm"] + (1 - ens_w) * frame["pred_tft"]
    _log(f"LSTM+TFT (weight LSTM {ens_w:.2f}) test WMAPE {wmape(res.actual, res['pred_ens']) * 100:.2f}%")

    # ---- evaluation
    recipes = make_sample_recipes(meal)
    res = res.merge(meal[["meal_id", "category", "cuisine"]], on="meal_id", how="left")
    metrics = {"split": {"train_end": train_end, "val_end": val_end, "test_end": test_end},
               "ma_k": best_k, "ma_k_curve": k_curve.to_dict(orient="records"),
               "n_series": int(train[KEYS].drop_duplicates().shape[0]),
               "n_test_rows": int(len(res)), "models": {}, "training": training, "ens_weight": ens_w,
               "wmape_levels": wmape_levels(res, [f"pred_{m}" for m in MODELS])
               .rename(columns=lambda c: c.removeprefix("pred_")).to_dict(orient="index")}
    # prep factor: chosen on VALIDATION so each model's shortage is no worse than MA's
    ma_val_short = business_sim(vres.actual, vres.pred_ma)["shortage_units"]
    base = None
    for m in MODELS:
        col = f"pred_{m}"
        factor = 1.0 if m == "ma" else calibrate_factor(vres.actual, vres[col], ma_val_short)
        prep = res[col] * factor
        bs = business_sim(res.actual, res[col])
        bc = business_sim(res.actual, prep)
        ing = ingredient_waste(res.assign(pred=prep)[["meal_id", "actual", "pred"]], recipes)
        entry = {"test": all_metrics(res.actual, res[col]),
                 "val": all_metrics(vres.actual, vres[col]),
                 "bias_pct": float(res[col].sum() / res.actual.sum() - 1),
                 "prep_factor": factor,
                 "business": bs, "business_calibrated": bc, "ingredients": ing,
                 "wmape_by_category": res.groupby("category").apply(
                     lambda g: wmape(g.actual, g[col]), include_groups=False).to_dict()}
        if m == "ma":
            base = entry
        else:
            bb = base["business"]
            entry["waste_reduction_vs_ma"] = 1 - bc["waste_units"] / bb["waste_units"]
            entry["shortage_change_vs_ma"] = bc["shortage_units"] / bb["shortage_units"] - 1
            entry["waste_reduction_vs_ma_raw"] = 1 - bs["waste_units"] / bb["waste_units"]
            entry["shortage_change_vs_ma_raw"] = bs["shortage_units"] / bb["shortage_units"] - 1
            entry["ingredient_waste_reduction_vs_ma"] = {
                u: 1 - ing[u]["waste"] / base["ingredients"][u]["waste"] for u in ing}
        metrics["models"][m] = entry
        _log(f"{model_name(m)}: prep factor {factor:.3f} (fit on validation)")

    # ---- artifacts
    res.to_csv(out / "test_predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    (out / "config.json").write_text(json.dumps({
        "ma_k": best_k, "model_cfg": Forecaster("tft", cfg).cfg, "padding": "left-pad 0 orders, is_listed=0",
        "horizon": "1 week rolling", "limit_series": limit}, indent=2), encoding="utf-8")
    meal.to_csv(out / "meal_info.csv", index=False)
    center.to_csv(out / "fulfilment_center_info.csv", index=False)
    recipes.to_csv(out / "recipes.csv", index=False)
    train[train.week > test_end - 40].to_csv(out / "sample_sales.csv", index=False)
    _log(f"artifacts written to {out.resolve()}")
    return {"metrics": metrics, "test": res, "val": vres, "k_curve": k_curve, "recipes": recipes,
            "history": history}


def bk(entry: dict) -> str:
    """Business results key: calibrated prep when available (older metrics only have raw)."""
    return "business_calibrated" if "business_calibrated" in entry else "business"


def levels_table(metrics: dict, test: pd.DataFrame | None = None) -> pd.DataFrame:
    """WMAPE (%) per aggregation level x model; computed from test predictions if metrics lack it."""
    if "wmape_levels" in metrics:
        t = pd.DataFrame(metrics["wmape_levels"]).T
    else:
        cols = [c for c in test.columns if c.startswith("pred_")]
        t = wmape_levels(test, cols).rename(columns=lambda c: c.removeprefix("pred_"))
    return t.rename(columns=lambda m: model_name(m, metrics)).round(2)


def summary_table(metrics: dict) -> pd.DataFrame:
    """Accuracy of raw forecasts; business columns use ceil(prep factor x forecast)."""
    rows = []
    for m, e in metrics["models"].items():
        rows.append({"model": model_name(m, metrics),
                     "test WMAPE %": e["test"]["WMAPE"] * 100, "MAE": e["test"]["MAE"],
                     "RMSE": e["test"]["RMSE"], "val WMAPE %": e["val"]["WMAPE"] * 100,
                     "bias %": e.get("bias_pct", np.nan) * 100,
                     "prep factor": e.get("prep_factor", 1.0),
                     "waste % of demand": e[bk(e)]["waste_pct"] * 100,
                     "shortage % of demand": e[bk(e)]["shortage_pct"] * 100,
                     "stock-out rate %": e[bk(e)]["stockout_rate"] * 100,
                     "waste reduction vs MA %": e.get("waste_reduction_vs_ma", np.nan) * 100})
    return pd.DataFrame(rows).round(2)
