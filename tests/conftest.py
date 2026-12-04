import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def make_synthetic(n_centers=2, n_meals=2, n_weeks=10, seed=0, drop=None):
    """Synthetic data in the Kaggle schema. drop: list of (center, meal, week) rows to remove."""
    rng = np.random.default_rng(seed)
    rows, rid = [], 1
    centers = [10 + i for i in range(n_centers)]
    meals = [1000 + j for j in range(n_meals)]
    for w in range(1, n_weeks + 1):
        for c in centers:
            for m in meals:
                base = 100.0 + 10 * (m - 1000)
                rows.append(dict(id=rid, week=w, center_id=c, meal_id=m,
                                 checkout_price=base + w, base_price=base + 20,
                                 emailer_for_promotion=int(w % 4 == 0),
                                 homepage_featured=0,
                                 num_orders=int(50 + 5 * (c - 10) + 3 * (m - 1000) + rng.integers(0, 20))))
                rid += 1
    sales = pd.DataFrame(rows)
    if drop:
        for c, m, w in drop:
            sales = sales[~((sales.center_id == c) & (sales.meal_id == m) & (sales.week == w))]
    cats = ["Beverages", "Pizza", "Rice Bowl", "Salad", "Soup", "Pasta"]
    cuis = ["Thai", "Italian", "Indian", "Continental"]
    meal = pd.DataFrame({"meal_id": meals,
                         "category": [cats[j % len(cats)] for j in range(n_meals)],
                         "cuisine": [cuis[j % len(cuis)] for j in range(n_meals)]})
    center = pd.DataFrame({"center_id": centers, "city_code": [500 + i for i in range(n_centers)],
                           "region_code": [50] * n_centers,
                           "center_type": [["TYPE_A", "TYPE_B", "TYPE_C"][i % 3] for i in range(n_centers)],
                           "op_area": [3.5 + 0.1 * i for i in range(n_centers)]})
    return sales.reset_index(drop=True), meal, center


@pytest.fixture
def synth():
    return make_synthetic()
