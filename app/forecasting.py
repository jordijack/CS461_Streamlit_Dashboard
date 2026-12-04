"""Data preparation, metrics, moving-average baseline and business simulation.

Shared by the Kaggle notebook (via %%writefile) and the Streamlit app.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

KEYS = ["center_id", "meal_id"]
REQUIRED_SALES_COLS = ["week", "center_id", "meal_id", "checkout_price", "base_price",
                       "emailer_for_promotion", "homepage_featured", "num_orders"]
PRICE_COLS = ["checkout_price", "base_price"]
PROMO_COLS = ["emailer_for_promotion", "homepage_featured"]
MEAL_COLS = ["meal_id", "category", "cuisine"]
CENTER_COLS = ["center_id", "city_code", "region_code", "center_type", "op_area"]


# ---------------------------------------------------------------- loading
def load_raw(data_dir: str):
    train = pd.read_csv(os.path.join(data_dir, "train.csv"))
    meal = pd.read_csv(os.path.join(data_dir, "meal_info.csv"))
    center = pd.read_csv(os.path.join(data_dir, "fulfilment_center_info.csv"))
    return train, meal, center


def validate_sales(df: pd.DataFrame) -> list[str]:
    """Return the required columns that are missing (empty list = OK).
    num_orders may be absent/NaN on future 'plan' rows, but the column must exist."""
    return [c for c in REQUIRED_SALES_COLS if c not in df.columns]


def add_plan_rows(sales: pd.DataFrame, week: int) -> pd.DataFrame:
    """If `week` has no rows, add one 'plan' row per series active in the latest week:
    last known prices, no promotion, num_orders NaN. Existing rows for `week` are kept."""
    if (sales["week"] == week).any():
        return sales
    hist = sales[sales["week"] < week]
    last_week = hist["week"].max()
    plan = hist[hist["week"] == last_week].copy()
    plan["week"] = week
    plan["num_orders"] = np.nan
    plan[PROMO_COLS] = 0
    return pd.concat([sales, plan], ignore_index=True)


# ---------------------------------------------------------------- panel
def build_panel(sales: pd.DataFrame, meal: pd.DataFrame, center: pd.DataFrame,
                until_week: int | None = None) -> pd.DataFrame:
    """Full weekly grid per (center, meal) from the series' first week to `until_week`.

    Missing weeks: num_orders=0, is_listed=0, prices forward/back-filled, promo flags 0.
    Rows with NaN num_orders (future plan rows) keep is_listed=1 and num_orders NaN.
    """
    s = sales[REQUIRED_SALES_COLS].copy()
    s = s.drop_duplicates(subset=KEYS + ["week"], keep="last")
    last = int(s["week"].max()) if until_week is None else int(until_week)
    first = s.groupby(KEYS)["week"].min().rename("first_week").reset_index()

    grids = [pd.DataFrame({"center_id": r.center_id, "meal_id": r.meal_id,
                           "week": np.arange(int(r.first_week), last + 1)})
             for r in first.itertuples() if r.first_week <= last]
    grid = pd.concat(grids, ignore_index=True)

    p = grid.merge(s, on=KEYS + ["week"], how="left", indicator=True)
    p["is_listed"] = (p.pop("_merge") == "both").astype(int)
    p = p.sort_values(KEYS + ["week"]).reset_index(drop=True)
    p.loc[p.is_listed == 0, "num_orders"] = 0.0
    p[PRICE_COLS] = p.groupby(KEYS)[PRICE_COLS].transform(lambda x: x.ffill().bfill())
    p[PROMO_COLS] = p[PROMO_COLS].fillna(0).astype(int)
    p["discount"] = (1 - p["checkout_price"] / p["base_price"]).fillna(0)
    woy = 2 * np.pi * (p["week"] % 52) / 52
    p["woy_sin"], p["woy_cos"] = np.sin(woy), np.cos(woy)

    p = p.merge(meal[MEAL_COLS], on="meal_id", how="left")
    p = p.merge(center[CENTER_COLS], on="center_id", how="left")
    for c in ["category", "cuisine", "center_type"]:
        p[c] = p[c].fillna("UNKNOWN")
    for c in ["city_code", "region_code", "op_area"]:
        p[c] = p[c].fillna(-1)
    return add_promo_features(p)


def add_promo_features(p: pd.DataFrame) -> pd.DataFrame:
    """Price / promotion context of the week (all known when the week is planned):
    price_change   checkout price vs the series' previous week (-1..1)
    rel_price      checkout price vs the same meal's mean price in all centers that week
    cat_promo_share share of the OTHER listed meals of the same center x category on promotion
                   (a promoted neighbour can pull orders away)."""
    p = p.sort_values(KEYS + ["week"])
    p["price_change"] = p.groupby(KEYS)["checkout_price"].pct_change().fillna(0).clip(-1, 1)
    meal_mean = p.groupby(["week", "meal_id"])["checkout_price"].transform("mean")
    p["rel_price"] = (p["checkout_price"] / meal_mean - 1).replace([np.inf, -np.inf], 0).fillna(0).clip(-1, 1)
    promo = ((p["emailer_for_promotion"] + p["homepage_featured"]) > 0).astype(float) * p["is_listed"]
    grp = [p["week"], p["center_id"], p["category"]]
    n = p["is_listed"].groupby(grp).transform("sum") - p["is_listed"]
    k = promo.groupby(grp).transform("sum") - promo
    p["cat_promo_share"] = (k / n.where(n > 0)).fillna(0)
    return p.reset_index(drop=True)


# ---------------------------------------------------------------- metrics
def wmape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.abs(y_true - y_pred).sum() / np.abs(y_true).sum())


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, float) - np.asarray(y_pred, float)) ** 2)))


# level name -> keys to sum over (per week) before scoring
WMAPE_LEVELS = {
    "center × meal": ["center_id", "meal_id"],
    "meal (all centers)": ["meal_id"],
    "category × center": ["category", "center_id"],
    "center (all meals)": ["center_id"],
}


def wmape_levels(df: pd.DataFrame, pred_cols: list[str]) -> pd.DataFrame:
    """WMAPE (%) per aggregation level: sum actual and forecasts per week x keys, then score.
    df needs week, center_id, meal_id, category, actual and the prediction columns."""
    out = {}
    for level, keys in WMAPE_LEVELS.items():
        g = df.groupby(["week"] + keys)[["actual"] + pred_cols].sum()
        out[level] = {c: wmape(g["actual"], g[c]) * 100 for c in pred_cols}
    return pd.DataFrame(out).T.loc[list(WMAPE_LEVELS)]


def all_metrics(y_true, y_pred) -> dict:
    return {"WMAPE": wmape(y_true, y_pred), "MAE": mae(y_true, y_pred), "RMSE": rmse(y_true, y_pred)}


# ---------------------------------------------------------------- baseline
def ma_rolling_forecast(sales: pd.DataFrame, weeks, k: int) -> pd.DataFrame:
    """1-week-ahead moving average: forecast for week t = mean of the series' rows in [t-k, t-1].

    Fallback when the series has no rows in the window: meal mean in the window -> global mean.
    Output rows: those present in `sales` at week t; if week t has no rows (true future),
    every series seen in the window.
    """
    hist = sales[sales["num_orders"].notna()]
    out = []
    for t in weeks:
        window = hist[(hist["week"] >= t - k) & (hist["week"] <= t - 1)]
        target = sales.loc[sales["week"] == t, KEYS + ["week"]].drop_duplicates()
        if target.empty:
            target = window[KEYS].drop_duplicates().assign(week=t)
        ser = window.groupby(KEYS)["num_orders"].mean().rename("pred").reset_index()
        meal_avg = window.groupby("meal_id")["num_orders"].mean().rename("meal_pred").reset_index()
        g = window["num_orders"].mean() if len(window) else 0.0
        o = target.merge(ser, on=KEYS, how="left").merge(meal_avg, on="meal_id", how="left")
        o["pred"] = o["pred"].fillna(o["meal_pred"]).fillna(g)
        out.append(o.drop(columns="meal_pred"))
    res = pd.concat(out, ignore_index=True)[["week"] + KEYS + ["pred"]]
    return res.sort_values(["week"] + KEYS).reset_index(drop=True)


# ---------------------------------------------------------------- business
def business_sim(y_true, y_pred) -> dict:
    """Prepare ceil(pred) servings for each row and compare with actual orders."""
    y = np.asarray(y_true, float)
    prep = np.ceil(np.clip(np.asarray(y_pred, float) - 1e-9, 0, None))
    waste = np.clip(prep - y, 0, None).sum()
    short = np.clip(y - prep, 0, None).sum()
    total = y.sum()
    return {"waste_units": float(waste), "shortage_units": float(short),
            "waste_pct": float(waste / total), "shortage_pct": float(short / total),
            "stockout_rate": float(np.mean(prep < y))}


def calibrate_factor(y_true, y_pred, max_shortage: float, lo: float = 1.0, hi: float = 2.0,
                     step: float = 0.005) -> float:
    """Smallest factor a in [lo, hi] such that preparing ceil(a * pred) leaves a shortage
    no larger than `max_shortage`. Fit on VALIDATION data only. Returns hi if none qualifies."""
    for a in np.arange(lo, hi + step / 2, step):
        if business_sim(y_true, np.asarray(y_pred, float) * a)["shortage_units"] <= max_shortage:
            return float(round(a, 4))
    return float(hi)
