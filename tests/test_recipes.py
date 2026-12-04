import pandas as pd
import pytest

from app.recipes import ingredient_waste, make_sample_recipes, prep_list, shopping_list

MEAL = pd.DataFrame({"meal_id": [1, 2, 3],
                     "category": ["Pizza", "Beverages", "Something New"],
                     "cuisine": ["Italian", "Thai", "Indian"]})
REC = pd.DataFrame({"meal_id": [1, 1, 2], "ingredient": ["flour", "cheese", "flour"],
                    "qty_per_serving": [100.0, 50.0, 10.0], "unit": ["g", "g", "g"]})


def test_sample_recipes_cover_every_meal():
    r = make_sample_recipes(MEAL)
    assert list(r.columns) == ["meal_id", "ingredient", "qty_per_serving", "unit"]
    counts = r.groupby("meal_id").size()
    assert set(counts.index) == {1, 2, 3} and (counts >= 3).all()
    pd.testing.assert_frame_equal(r, make_sample_recipes(MEAL))  # deterministic


def test_prep_list_rounds_servings_up():
    prep, missing = prep_list(pd.DataFrame({"meal_id": [1], "pred": [2.1]}), REC)
    flour = prep[prep.ingredient == "flour"].iloc[0]
    assert flour.qty == pytest.approx(300.0) and flour.servings == 3
    assert missing == []


def test_prep_list_reports_missing_meal():
    prep, missing = prep_list(pd.DataFrame({"meal_id": [1, 9], "pred": [1, 5]}), REC)
    assert missing == [9]
    assert set(prep.meal_id) == {1}


def test_shopping_list_sums_and_buffers():
    prep, _ = prep_list(pd.DataFrame({"meal_id": [1, 2], "pred": [1, 2]}), REC)
    sl = shopping_list(prep, buffer_pct=10).set_index("ingredient")
    assert sl.loc["flour", "qty"] == pytest.approx((100 + 20) * 1.1)
    assert sl.loc["cheese", "qty"] == pytest.approx(55.0)


def test_ingredient_waste():
    df = pd.DataFrame({"meal_id": [1, 1], "actual": [2, 5], "pred": [3.5, 4]})
    w = ingredient_waste(df, REC)
    # row1: prep 4, actual 2 -> 2 servings over; row2: prep 4, actual 5 -> 1 short
    assert w["g"]["waste"] == pytest.approx(2 * 150)
    assert w["g"]["shortage"] == pytest.approx(1 * 150)
