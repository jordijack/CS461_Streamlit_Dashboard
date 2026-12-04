"""App-side logic kept free of Streamlit so it can be unit-tested."""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import pandas as pd

from app.forecasting import KEYS, add_plan_rows, build_panel, ma_rolling_forecast, validate_sales

ROOT = Path(__file__).resolve().parents[1]


def artifacts_dir() -> Path:
    return Path(os.environ.get("CS461_ARTIFACTS", ROOT / "artifacts"))


def load_sales(file) -> tuple[pd.DataFrame | None, str | None]:
    """Read an uploaded CSV. Returns (df, None) or (None, error message)."""
    try:
        if hasattr(file, "seek"):
            file.seek(0)
        df = pd.read_csv(file)
    except Exception as e:  # noqa: BLE001 - shown to the user
        return None, f"อ่านไฟล์ CSV ไม่ได้: {e}"
    missing = validate_sales(df)
    if missing:
        return None, "ไฟล์ยอดขายขาดคอลัมน์: " + ", ".join(missing)
    df = df.dropna(subset=["week", "center_id", "meal_id"])
    df[["week", "center_id", "meal_id"]] = df[["week", "center_id", "meal_id"]].astype(int)
    if df["num_orders"].notna().sum() == 0:
        return None, "ไฟล์ยอดขายไม่มียอดสั่ง (num_orders) เลย"
    return df, None


def week_to_date(week: int, week1: dt.date) -> dt.date:
    return week1 + dt.timedelta(days=7 * (int(week) - 1))


def week_options(sales: pd.DataFrame, min_history: int = 4) -> list[int]:
    """Weeks that can be forecast: backtest weeks with >= min_history weeks of actuals before them,
    plus weeks with plan rows, plus the week right after the last actual week."""
    actual_weeks = sorted(sales.loc[sales["num_orders"].notna(), "week"].unique())
    last = int(actual_weeks[-1])
    first = int(actual_weeks[0])
    weeks = {int(w) for w in actual_weeks if w >= first + min_history}
    weeks |= {int(w) for w in sales.loc[sales["num_orders"].isna(), "week"].unique() if w == last + 1}
    weeks.add(last + 1)
    return sorted(weeks)


def load_artifacts(path: Path | None = None) -> dict:
    path = Path(path) if path else artifacts_dir()
    a = {"path": path, "ok": (path / "meal_info.csv").exists()}
    if not a["ok"]:
        return a
    a["meal"] = pd.read_csv(path / "meal_info.csv")
    a["center"] = pd.read_csv(path / "fulfilment_center_info.csv")
    a["recipes"] = pd.read_csv(ROOT / "data" / "recipes.csv") if (ROOT / "data" / "recipes.csv").exists() \
        else pd.read_csv(path / "recipes.csv")
    a["sample_sales"] = path / "sample_sales.csv"
    a["metrics"] = json.loads((path / "metrics.json").read_text(encoding="utf-8")) \
        if (path / "metrics.json").exists() else None
    a["test"] = pd.read_csv(path / "test_predictions.csv") if (path / "test_predictions.csv").exists() else None
    a["models"] = [m for m in ("lstm", "tft") if (path / m / "model.pt").exists()]
    a["ma_k"] = a["metrics"]["ma_k"] if a["metrics"] else 4
    a["ens_weight"] = float(a["metrics"].get("ens_weight", 0.5)) if a["metrics"] else 0.5
    return a


SOURCE_NAMES = {"lstm": "LSTM", "tft": "TFT", "ens": "LSTM+TFT"}


def forecast_week(sales: pd.DataFrame, meal: pd.DataFrame, center: pd.DataFrame, week: int,
                  model: str, forecaster=None, ma_k: int = 4, ens_weight: float = 0.5) -> pd.DataFrame:
    """Forecast every series for `week`. Returns [center_id, meal_id, pred, source, actual].
    "ens" takes [lstm, tft] forecasters: ens_weight * LSTM + (1 - ens_weight) * TFT."""
    s = add_plan_rows(sales, week)
    s = s[s["week"] <= week]
    ma = ma_rolling_forecast(s, [week], ma_k)[KEYS + ["pred"]]
    out = ma.assign(source="MA")
    if model != "ma" and forecaster is not None:
        fs = forecaster if isinstance(forecaster, (list, tuple)) else [forecaster]
        panel = build_panel(s, meal, center, until_week=week)
        parts = [f.predict_rolling(panel, [week])[KEYS + ["pred"]].set_index(KEYS)["pred"] for f in fs]
        w = [ens_weight, 1 - ens_weight] if len(parts) == 2 else [1 / len(parts)] * len(parts)
        both = pd.concat(parts, axis=1)
        dl = (both * w).sum(axis=1, min_count=len(parts)).where(both.notna().all(axis=1))
        dl = dl.rename("dl").reset_index()
        out = out.merge(dl, on=KEYS, how="left")
        has = out["dl"].notna()
        out.loc[has, "pred"] = out.loc[has, "dl"]
        out.loc[has, "source"] = SOURCE_NAMES.get(model, model.upper())
        out = out.drop(columns="dl")
    act = s.loc[s["week"] == week, KEYS + ["num_orders"]].rename(columns={"num_orders": "actual"})
    return out.merge(act, on=KEYS, how="left")

