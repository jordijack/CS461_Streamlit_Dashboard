import numpy as np
import pandas as pd
import pytest

from app.forecasting import (build_panel, business_sim, ma_rolling_forecast,
                             validate_sales, wmape)
from tests.conftest import make_synthetic


def test_wmape_basic():
    assert wmape([10, 10], [8, 12]) == pytest.approx(0.2)


def test_build_panel_fills_gaps():
    sales, meal, center = make_synthetic(drop=[(10, 1000, 5)])
    panel = build_panel(sales, meal, center)
    row = panel[(panel.center_id == 10) & (panel.meal_id == 1000) & (panel.week == 5)].iloc[0]
    prev = sales[(sales.center_id == 10) & (sales.meal_id == 1000) & (sales.week == 4)].iloc[0]
    assert row.num_orders == 0
    assert row.is_listed == 0
    assert row.checkout_price == prev.checkout_price
    assert row.emailer_for_promotion == 0
    assert {"discount", "woy_sin", "woy_cos", "category", "center_type"} <= set(panel.columns)
    # 2 centers x 2 meals x 10 weeks, full grid
    assert len(panel) == 40


def test_ma_rolling_uses_only_past():
    sales, _, _ = make_synthetic()
    p1 = ma_rolling_forecast(sales, [8], k=2)
    s2 = sales.copy()
    s2.loc[s2.week == 8, "num_orders"] += 1000
    p2 = ma_rolling_forecast(s2, [8], k=2)
    pd.testing.assert_frame_equal(p1, p2)
    r = p1[(p1.center_id == 10) & (p1.meal_id == 1000)].iloc[0]
    y = sales[(sales.center_id == 10) & (sales.meal_id == 1000)].set_index("week")["num_orders"]
    assert r.pred == pytest.approx((y[6] + y[7]) / 2)


def test_ma_unseen_series_fallback():
    sales, _, _ = make_synthetic()
    new = sales[(sales.week == 10) & (sales.center_id == 10) & (sales.meal_id == 1000)].copy()
    new["center_id"] = 99
    s = pd.concat([sales, new], ignore_index=True)
    p = ma_rolling_forecast(s, [10], k=3)
    r = p[(p.center_id == 99)].iloc[0]
    window = sales[(sales.week >= 7) & (sales.week <= 9) & (sales.meal_id == 1000)]
    assert r.pred == pytest.approx(window.num_orders.mean())
    assert p.pred.notna().all()


def test_ma_future_week_without_rows_forecasts_all_series():
    sales, _, _ = make_synthetic()
    p = ma_rolling_forecast(sales, [11], k=2)
    assert len(p) == 4 and p.pred.notna().all()


def test_business_sim():
    r = business_sim([10, 10], [12.2, 7])
    assert r["waste_units"] == 3
    assert r["shortage_units"] == 3
    assert r["stockout_rate"] == 0.5


def test_validate_sales_reports_missing():
    sales, _, _ = make_synthetic()
    assert validate_sales(sales) == []
    assert validate_sales(sales.drop(columns="checkout_price")) == ["checkout_price"]


def test_add_plan_rows_for_future_week():
    from app.forecasting import add_plan_rows
    sales, _, _ = make_synthetic(drop=[(11, 1001, 10)])
    out = add_plan_rows(sales, 11)
    plan = out[out.week == 11]
    assert len(plan) == 3  # only series that have a row in the last week (10)
    assert plan.num_orders.isna().all()
    assert (plan.emailer_for_promotion == 0).all() and (plan.homepage_featured == 0).all()
    last = sales[(sales.week == 10) & (sales.center_id == 10) & (sales.meal_id == 1000)].iloc[0]
    assert plan[(plan.center_id == 10) & (plan.meal_id == 1000)].iloc[0].checkout_price == last.checkout_price
    # existing plan rows are kept as they are
    assert len(add_plan_rows(out, 11)) == len(out)
    # backtest week (rows exist) -> unchanged
    assert len(add_plan_rows(sales, 9)) == len(sales)


def test_calibrate_factor_matches_shortage_budget():
    from app.forecasting import calibrate_factor
    y = np.array([10, 10, 10, 10])
    pred = np.array([8, 8, 8, 8])          # shortage 8 at factor 1
    assert calibrate_factor(y, pred, max_shortage=8) == pytest.approx(1.0)
    f = calibrate_factor(y, pred, max_shortage=0)
    assert f == pytest.approx(1.13)  # ceil(8 * 1.13) = 10 servings covers demand
    assert business_sim(y, pred * f)["shortage_units"] == 0
    assert calibrate_factor(y, np.zeros(4), max_shortage=0) == 2.0  # capped


def test_wmape_levels_aggregates_before_scoring():
    from app.forecasting import WMAPE_LEVELS, wmape_levels
    df = pd.DataFrame({"week": [1, 1, 1, 1], "center_id": [10, 11, 10, 11], "meal_id": [1, 1, 2, 2],
                       "category": ["A", "A", "B", "B"], "actual": [10, 10, 10, 10],
                       "pred_x": [15, 5, 10, 10]})
    t = wmape_levels(df, ["pred_x"])
    assert list(t.index) == list(WMAPE_LEVELS)
    assert t.loc["center × meal", "pred_x"] == pytest.approx(10 / 40 * 100)
    # errors of +5 and -5 cancel when meal 1 is summed over centers
    assert t.loc["meal (all centers)", "pred_x"] == pytest.approx(0.0)
    assert t.loc["center (all meals)", "pred_x"] == pytest.approx(10 / 40 * 100)
