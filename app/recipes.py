"""Sample recipes (SYNTHETIC), prep list, shopping list, ingredient-level waste."""
from __future__ import annotations

import numpy as np
import pandas as pd

RECIPE_COLS = ["meal_id", "ingredient", "qty_per_serving", "unit"]

# Base template per meal category: (ingredient, qty per serving, unit). SAMPLE DATA, not real recipes.
CATEGORY_TEMPLATES = {
    "Beverages":    [("tea/coffee base", 15, "g"), ("milk", 150, "ml"), ("sugar", 20, "g"), ("ice", 100, "g")],
    "Biryani":      [("basmati rice", 150, "g"), ("chicken", 120, "g"), ("onion", 50, "g"), ("yogurt", 30, "g"), ("ghee", 15, "g")],
    "Desserts":     [("flour", 60, "g"), ("sugar", 40, "g"), ("butter", 25, "g"), ("egg", 1, "pc"), ("cream", 40, "ml")],
    "Extras":       [("potato", 150, "g"), ("cooking oil", 20, "ml"), ("salt", 2, "g")],
    "Fish":         [("fish fillet", 180, "g"), ("lemon", 0.25, "pc"), ("garlic", 8, "g"), ("cooking oil", 15, "ml")],
    "Other Snacks": [("flour", 80, "g"), ("potato", 60, "g"), ("cooking oil", 25, "ml"), ("onion", 30, "g")],
    "Pasta":        [("dry pasta", 110, "g"), ("tomato sauce", 120, "g"), ("cheese", 30, "g"), ("garlic", 5, "g")],
    "Pizza":        [("pizza dough", 220, "g"), ("tomato sauce", 80, "g"), ("cheese", 120, "g"), ("topping meat", 60, "g")],
    "Rice Bowl":    [("jasmine rice", 180, "g"), ("chicken", 100, "g"), ("vegetables", 60, "g"), ("egg", 1, "pc")],
    "Salad":        [("lettuce", 100, "g"), ("tomato", 60, "g"), ("cucumber", 50, "g"), ("dressing", 30, "ml")],
    "Sandwich":     [("bread", 2, "slice"), ("chicken", 70, "g"), ("cheese", 25, "g"), ("lettuce", 20, "g")],
    "Seafood":      [("shrimp", 150, "g"), ("garlic", 8, "g"), ("butter", 15, "g"), ("vegetables", 50, "g")],
    "Soup":         [("stock", 300, "ml"), ("vegetables", 80, "g"), ("chicken", 50, "g"), ("cream", 20, "ml")],
    "Starters":     [("chicken", 120, "g"), ("flour", 30, "g"), ("cooking oil", 20, "ml"), ("dipping sauce", 25, "ml")],
}
DEFAULT_TEMPLATE = [("main protein", 120, "g"), ("vegetables", 80, "g"), ("cooking oil", 15, "ml")]
CUISINE_EXTRA = {
    "Thai": ("thai curry paste", 15, "g"),
    "Indian": ("masala spice mix", 8, "g"),
    "Italian": ("olive oil", 10, "ml"),
    "Continental": ("herb seasoning", 3, "g"),
}


def make_sample_recipes(meal: pd.DataFrame) -> pd.DataFrame:
    """Deterministic SAMPLE recipes from each meal's category and cuisine."""
    rows = []
    for m in meal.sort_values("meal_id").itertuples():
        factor = 0.9 + (int(m.meal_id) % 5) * 0.05      # small per-meal variation
        items = list(CATEGORY_TEMPLATES.get(m.category, DEFAULT_TEMPLATE))
        if m.cuisine in CUISINE_EXTRA:
            items.append(CUISINE_EXTRA[m.cuisine])
        for ing, qty, unit in items:
            q = qty if unit in ("pc", "slice") else round(qty * factor, 1)
            rows.append((int(m.meal_id), ing, float(q), unit))
    return pd.DataFrame(rows, columns=RECIPE_COLS)


def _servings(pred) -> np.ndarray:
    return np.ceil(np.clip(np.asarray(pred, float) - 1e-9, 0, None))


def prep_list(forecast: pd.DataFrame, recipes: pd.DataFrame):
    """forecast needs meal_id and pred (one row per meal, or per center x meal).
    Returns (prep DataFrame[meal_id, servings, ingredient, qty, unit, ...], missing meal_ids)."""
    f = forecast.copy()
    f["servings"] = _servings(f["pred"])
    rec = recipes[RECIPE_COLS].dropna(subset=["meal_id", "ingredient"])
    missing = sorted(set(f["meal_id"]) - set(rec["meal_id"]))
    prep = f.merge(rec, on="meal_id", how="inner")
    prep["qty"] = prep["servings"] * prep["qty_per_serving"].astype(float)
    return prep, [int(x) for x in missing]


def shopping_list(prep: pd.DataFrame, buffer_pct: float = 0.0) -> pd.DataFrame:
    sl = prep.groupby(["ingredient", "unit"], as_index=False)["qty"].sum()
    sl["qty"] = sl["qty"] * (1 + buffer_pct / 100.0)
    return sl.sort_values("ingredient").reset_index(drop=True)[["ingredient", "unit", "qty"]]


def ingredient_waste(df: pd.DataFrame, recipes: pd.DataFrame) -> dict:
    """df: rows with meal_id, actual, pred. Over/under-prepared ingredient quantity per unit."""
    d = df[["meal_id", "actual", "pred"]].copy()
    prep = _servings(d["pred"])
    d["over"] = np.clip(prep - d["actual"], 0, None)
    d["under"] = np.clip(d["actual"] - prep, 0, None)
    per_meal = d.groupby("meal_id")[["over", "under"]].sum().reset_index()
    m = per_meal.merge(recipes[RECIPE_COLS], on="meal_id", how="inner")
    m["waste"] = m["over"] * m["qty_per_serving"]
    m["shortage"] = m["under"] * m["qty_per_serving"]
    tot = m.groupby("unit")[["waste", "shortage"]].sum()
    return {u: {"waste": float(r.waste), "shortage": float(r.shortage)} for u, r in tot.iterrows()}
