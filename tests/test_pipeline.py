import json

import pytest

from app.pipeline import run, summary_table
from tests.conftest import make_synthetic


def test_pipeline_end_to_end(tmp_path):
    sales, meal, center = make_synthetic(n_centers=3, n_meals=3, n_weeks=70)
    d = tmp_path / "raw"
    d.mkdir()
    sales.to_csv(d / "train.csv", index=False)
    meal.to_csv(d / "meal_info.csv", index=False)
    center.to_csv(d / "fulfilment_center_info.csv", index=False)
    out = tmp_path / "artifacts"
    r = run(str(d), str(out), max_epochs=1, cfg={"input_chunk_length": 8, "hidden": 8, "batch_size": 64})

    for f in ["test_predictions.csv", "metrics.json", "config.json", "recipes.csv", "sample_sales.csv",
              "meal_info.csv", "fulfilment_center_info.csv", "lstm/model.pt", "tft/meta.pkl"]:
        assert (out / f).exists(), f
    m = json.loads((out / "metrics.json").read_text())
    assert m["split"] == {"train_end": 50, "val_end": 60, "test_end": 70}
    assert set(m["models"]) == {"ma", "lstm", "tft", "ens"}
    assert "waste_reduction_vs_ma" in m["models"]["tft"]
    assert len(r["test"]) == 9 * 10
    assert r["test"][["pred_ma", "pred_lstm", "pred_tft"]].notna().all().all()
    assert len(summary_table(m)) == 4


def test_pipeline_calibrates_on_validation(tmp_path):
    sales, meal, center = make_synthetic(n_centers=3, n_meals=3, n_weeks=70)
    d = tmp_path / "raw"
    d.mkdir()
    sales.to_csv(d / "train.csv", index=False)
    meal.to_csv(d / "meal_info.csv", index=False)
    center.to_csv(d / "fulfilment_center_info.csv", index=False)
    r = run(str(d), str(tmp_path / "a"), max_epochs=1,
            cfg={"input_chunk_length": 8, "hidden": 8, "batch_size": 64})
    m = r["metrics"]["models"]
    assert m["ma"]["prep_factor"] == 1.0
    for k in ["lstm", "tft"]:
        e = m[k]
        assert 1.0 <= e["prep_factor"] <= 2.0
        assert {"business", "business_calibrated", "waste_reduction_vs_ma",
                "waste_reduction_vs_ma_raw"} <= set(e)
    cols = summary_table(r["metrics"]).columns
    assert "prep factor" in cols


def test_pipeline_ensemble_and_levels(tmp_path):
    sales, meal, center = make_synthetic(n_centers=3, n_meals=3, n_weeks=70)
    d = tmp_path / "raw"
    d.mkdir()
    sales.to_csv(d / "train.csv", index=False)
    meal.to_csv(d / "meal_info.csv", index=False)
    center.to_csv(d / "fulfilment_center_info.csv", index=False)
    r = run(str(d), str(tmp_path / "a"), max_epochs=1,
            cfg={"input_chunk_length": 8, "hidden": 8, "batch_size": 64})
    t = r["test"]
    w = r["metrics"]["ens_weight"]
    assert 0 <= w <= 1
    assert ((t.pred_ens - (w * t.pred_lstm + (1 - w) * t.pred_tft)).abs() < 1e-9).all()
    m = r["metrics"]
    assert set(m["models"]) == {"ma", "lstm", "tft", "ens"}
    lv = m["wmape_levels"]
    assert set(lv) == {"center × meal", "meal (all centers)", "category × center", "center (all meals)"}
    assert lv["center × meal"]["tft"] == pytest.approx(m["models"]["tft"]["test"]["WMAPE"] * 100)
    assert "LSTM+TFT" in set(summary_table(m)["model"])


def test_pipeline_learning_curves(tmp_path):
    sales, meal, center = make_synthetic(n_centers=3, n_meals=3, n_weeks=70)
    d = tmp_path / "raw"
    d.mkdir()
    sales.to_csv(d / "train.csv", index=False)
    meal.to_csv(d / "meal_info.csv", index=False)
    center.to_csv(d / "fulfilment_center_info.csv", index=False)
    out = tmp_path / "a"
    r = run(str(d), str(out), max_epochs=3,
            cfg={"input_chunk_length": 8, "hidden": 8, "batch_size": 64, "patience": 10})
    for k in ["lstm", "tft"]:
        h = r["history"][k]
        assert list(h.epoch) == [1, 2, 3]
        assert {"train_loss", "val_loss", "train_wmape", "val_wmape", "val_accuracy"} <= set(h.columns)
        assert h[["train_loss", "val_loss"]].notna().all().all()
        assert (out / k / "history.csv").exists()
        tr = r["metrics"]["training"][k]
        assert tr["epochs"] == 3 and 1 <= tr["best_epoch"] <= 3
    from app.models import Forecaster
    f = Forecaster.load(out / "tft")  # saved model must not carry the history callback
    assert not any(getattr(cb, "cs461_history", False) for cb in f.model.trainer_params.get("callbacks", []))


def test_bias_factor_and_ensemble_weight_helpers():
    import numpy as np
    from app.pipeline import best_ens_weight, best_scale
    a = np.array([100.0, 200, 300])
    assert best_scale(a, a / 1.1) == 1.1          # 10% under-forecast is scaled back up
    assert best_scale(a, a) == 1.0
    assert best_scale(a, a * 3) == 0.85           # stays within the small-correction range
    assert best_ens_weight(a, a, a * 2) == 1.0    # perfect LSTM gets all the weight
    assert best_ens_weight(a, a * 2, a) == 0.0


def test_promo_features():
    from app.forecasting import build_panel
    sales, meal, center = make_synthetic(n_centers=1, n_meals=3, n_weeks=6)
    meal["category"] = "Pizza"
    sales.loc[(sales.meal_id == 1000) & (sales.week == 4), "emailer_for_promotion"] = 1
    sales.loc[(sales.meal_id != 1000) & (sales.week == 4), "emailer_for_promotion"] = 0
    p = build_panel(sales, meal, center).set_index(["meal_id", "week"])
    # week 4: only meal 1000 is promoted -> meal 1001 sees 1 of its 2 neighbours on promotion
    assert p.loc[(1001, 4), "cat_promo_share"] == 0.5
    assert p.loc[(1000, 1), "price_change"] == 0
    assert abs(p.loc[(1000, 2), "price_change"] - (102 / 101 - 1)) < 1e-9
    assert {"price_change", "rel_price", "cat_promo_share"} <= set(p.columns)
