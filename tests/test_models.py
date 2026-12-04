import numpy as np
import pytest

from app.forecasting import build_panel
from app.models import Forecaster
from tests.conftest import make_synthetic

CFG = {"input_chunk_length": 8, "max_epochs": 1, "batch_size": 64, "hidden": 8}


@pytest.fixture(scope="module")
def data():
    sales, meal, center = make_synthetic(n_centers=3, n_meals=2, n_weeks=60, drop=[(10, 1000, 30)])
    # one series that launches late (week 50) -> needs padding
    sales = sales[~((sales.center_id == 12) & (sales.meal_id == 1001) & (sales.week < 50))]
    return sales, meal, center


@pytest.mark.parametrize("kind", ["lstm", "tft"])
def test_fit_predict_shape(data, kind):
    sales, meal, center = data
    panel = build_panel(sales, meal, center)
    f = Forecaster(kind, CFG).fit(panel, train_end=45, val_end=52)
    pred = f.predict_rolling(panel, weeks=list(range(55, 61)))
    assert len(pred) == 6 * 6
    assert list(pred.columns) == ["week", "center_id", "meal_id", "pred"]
    assert pred.pred.notna().all() and (pred.pred >= 0).all()


def test_predict_ignores_future_actuals(data):
    sales, meal, center = data
    panel = build_panel(sales, meal, center)
    f = Forecaster("tft", CFG).fit(panel, train_end=45, val_end=52)
    p1 = f.predict_rolling(panel, weeks=[58])
    panel2 = panel.copy()
    panel2.loc[panel2.week >= 58, "num_orders"] *= 10
    p2 = f.predict_rolling(panel2, weeks=[58])
    np.testing.assert_allclose(p1.pred.values, p2.pred.values, rtol=1e-5)


def test_predict_next_week_with_plan_row(data):
    sales, meal, center = data
    panel = build_panel(sales, meal, center, until_week=61)  # week 61 has no rows -> future
    f = Forecaster("lstm", CFG).fit(panel, train_end=45, val_end=52)
    pred = f.predict_rolling(panel, weeks=[61])
    assert len(pred) == 6 and pred.pred.notna().all()


def test_save_load_roundtrip(data, tmp_path):
    sales, meal, center = data
    panel = build_panel(sales, meal, center)
    f = Forecaster("tft", CFG).fit(panel, train_end=45, val_end=52)
    p1 = f.predict_rolling(panel, weeks=[59, 60])
    f.save(tmp_path / "tft")
    g = Forecaster.load(tmp_path / "tft")
    p2 = g.predict_rolling(panel, weeks=[59, 60])
    np.testing.assert_allclose(p1.pred.values, p2.pred.values, rtol=1e-5)


def test_unseen_series_flagged(data):
    sales, meal, center = data
    panel = build_panel(sales, meal, center)
    f = Forecaster("lstm", CFG).fit(panel[panel.center_id != 11], train_end=45, val_end=52)
    pred = f.predict_rolling(panel, weeks=[60])
    assert set(pred.center_id) == {10, 12}  # unseen center 11 is left for the MA fallback


def test_defaults_match_wmape():
    f = Forecaster("tft")
    assert f.cfg["loss"] == "l1" and f.cfg["target_transform"] == "series_mean"


@pytest.mark.parametrize("transform,loss", [("none", "l1"), ("log1p", "mse"), ("series_mean", "l1")])
def test_transform_and_loss_options(data, transform, loss):
    sales, meal, center = data
    panel = build_panel(sales, meal, center)
    # lr 1e-2: the tiny net must reach the data scale within 8 epochs for every option
    f = Forecaster("lstm", {**CFG, "max_epochs": 8, "lr": 1e-2, "target_transform": transform,
                            "loss": loss}).fit(panel, 45, 52)
    pred = f.predict_rolling(panel, weeks=[59, 60])
    assert len(pred) == 12 and (pred.pred >= 0).all()
    # forecasts should be on the order of the data (~50-80 orders), not log scale
    assert 5 < pred.pred.mean() < 500


def test_tft_uses_categorical_embeddings(data):
    sales, meal, center = data
    panel = build_panel(sales, meal, center)
    f = Forecaster("tft", CFG).fit(panel, 45, 52)
    emb = f.model.model_params["categorical_embedding_sizes"]
    assert set(emb) == {"center_type", "city_code", "region_code", "category", "cuisine"}


def test_series_mean_scales_per_series_and_roundtrips(data, tmp_path):
    sales, meal, center = data
    panel = build_panel(sales, meal, center)
    f = Forecaster("tft", {**CFG, "target_transform": "series_mean"}).fit(panel, 45, 52)
    hist = panel[(panel.week <= 45) & (panel.is_listed == 1)].groupby(["center_id", "meal_id"]).num_orders.mean()
    for k, v in hist.items():
        assert f.series_scale[k] == pytest.approx(max(v, 1.0))
    p1 = f.predict_rolling(panel, weeks=[60])
    f.save(tmp_path / "m")
    p2 = Forecaster.load(tmp_path / "m").predict_rolling(panel, weeks=[60])
    np.testing.assert_allclose(p1.pred.values, p2.pred.values, rtol=1e-5)
