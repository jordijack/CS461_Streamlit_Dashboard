import io
import os
from pathlib import Path

import pytest

from app.pipeline import run
from tests.conftest import make_synthetic

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("app")
    sales, meal, center = make_synthetic(n_centers=3, n_meals=3, n_weeks=70)
    raw = tmp / "raw"
    raw.mkdir()
    sales.to_csv(raw / "train.csv", index=False)
    meal.to_csv(raw / "meal_info.csv", index=False)
    center.to_csv(raw / "fulfilment_center_info.csv", index=False)
    run(str(raw), str(tmp / "artifacts"), max_epochs=1,
        cfg={"input_chunk_length": 8, "hidden": 8, "batch_size": 64})
    return tmp / "artifacts"


def test_load_sales_reports_missing_column():
    from app.service import load_sales
    sales, _, _ = make_synthetic()
    buf = io.StringIO(sales.drop(columns="checkout_price").to_csv(index=False))
    df, err = load_sales(buf)
    assert df is None and "checkout_price" in err


def test_week_options_limits_future_to_next_week():
    from app.service import week_options
    sales, _, _ = make_synthetic(n_weeks=10)
    assert week_options(sales) == [5, 6, 7, 8, 9, 10, 11]


def test_forecast_week_future_and_fallback(artifacts):
    from app.models import Forecaster
    from app.service import forecast_week, load_artifacts
    a = load_artifacts(artifacts)
    sales = make_synthetic(n_centers=3, n_meals=3, n_weeks=70)[0]
    new = sales[(sales.week >= 60) & (sales.center_id == 10)].assign(center_id=77)  # unseen center
    import pandas as pd
    sales = pd.concat([sales, new], ignore_index=True)
    f = Forecaster.load(artifacts / "tft")
    out = forecast_week(sales, a["meal"], a["center"], 71, "tft", f, a["ma_k"])
    assert len(out) == 12 and out.pred.notna().all() and (out.pred >= 0).all()
    assert set(out[out.center_id == 77].source) == {"MA"}
    assert set(out[out.center_id != 77].source) == {"TFT"}
    assert out.actual.isna().all()


def test_app_runs(artifacts):
    from streamlit.testing.v1 import AppTest
    os.environ["CS461_ARTIFACTS"] = str(artifacts)
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    for model in ["MA", "LSTM", "TFT", "LSTM+TFT"]:
        at.sidebar.selectbox("model").set_value(model).run()
        assert not at.exception, at.exception
        shop = [d for d in at.dataframe if "ingredient" in d.value.columns]
        assert shop and len(shop[-1].value) > 0


def test_load_sales_can_reread_same_upload():
    from app.service import load_sales
    sales, _, _ = make_synthetic()
    buf = io.BytesIO(sales.to_csv(index=False).encode())
    df1, err1 = load_sales(buf)
    df2, err2 = load_sales(buf)  # Streamlit hands the same UploadedFile to every rerun
    assert err1 is None and err2 is None and len(df1) == len(df2) == len(sales)


def test_forecast_week_ensemble_averages(artifacts):
    from app.models import Forecaster
    from app.service import forecast_week, load_artifacts
    a = load_artifacts(artifacts)
    sales = make_synthetic(n_centers=3, n_meals=3, n_weeks=70)[0]
    fl, ft = Forecaster.load(artifacts / "lstm"), Forecaster.load(artifacts / "tft")
    ol = forecast_week(sales, a["meal"], a["center"], 71, "lstm", fl, a["ma_k"])
    ot = forecast_week(sales, a["meal"], a["center"], 71, "tft", ft, a["ma_k"])
    oe = forecast_week(sales, a["meal"], a["center"], 71, "ens", [fl, ft], a["ma_k"])
    assert (abs(oe.pred.values - (ol.pred.values + ot.pred.values) / 2) < 1e-6).all()
    o3 = forecast_week(sales, a["meal"], a["center"], 71, "ens", [fl, ft], a["ma_k"], ens_weight=0.3)
    assert (abs(o3.pred.values - (0.3 * ol.pred.values + 0.7 * ot.pred.values)) < 1e-6).all()
    assert set(oe.source) == {"LSTM+TFT"}
