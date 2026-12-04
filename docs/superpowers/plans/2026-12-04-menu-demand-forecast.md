# Menu Demand Forecast + Prep List Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 1-week rolling forecasts of weekly orders per (center, meal) with MA / LSTM / TFT, a waste simulation, and a Streamlit prep/shopping-list app.

**Architecture:** One Python package `app/` holds all logic (features, metrics, baseline, darts models, recipes, simulation). `scripts/run_pipeline.py` trains + evaluates + writes `artifacts/`; locally it runs on a subset for smoke testing, on Kaggle on everything. `scripts/build_notebook.py` generates the Kaggle notebook by inlining `app/*.py` via `%%writefile`, so there is one source of truth. `app/app.py` (Streamlit) loads `artifacts/`.

**Tech Stack:** Python 3.11 (local `.venv`), pandas, numpy, darts (torch backend), streamlit, pytest, matplotlib.

**Spec:** `docs/superpowers/specs/2026-12-04-menu-demand-forecast-design.md`

## Global Constraints

- Series key = (`center_id`, `meal_id`); weekly; split train ≤ 125, val 126–135, test 136–145.
- Horizon = 1 week, rolling: the forecast for week t uses actual orders only up to week t−1.
- Metrics scored only on rows that exist in `train.csv` for the test weeks.
- WMAPE = Σ|y−ŷ| / Σ|y|. Target ≤ 20%; report the real number if missed.
- Waste reduction = (waste_MA − waste_model) / waste_MA, target ≥ 20%; always report shortage + stock-out rate next to it.
- Scalers/tuning fit on train/val only. Predictions clipped ≥ 0.
- Recipes are sample data and must be labelled so in the app.
- The folder is not a git repo: no commit steps.

## Review Focus

1. Uploaded sales CSV missing required columns → app shows which columns are missing, no traceback.
2. A (center, meal) not seen in training → MA fallback forecast, never NaN.
3. A meal with no recipe rows → listed in a warning; prep/shopping lists still produced for the others.
4. Target week more than 1 week past the last uploaded week → not selectable (week picker limited to `last_week + 1`, plus in-history weeks for backtesting).
5. Week with no planned price/promo row → last known price, promo = 0.

---

### Task 1: Environment

**Files:** Create `requirements.txt`, `.venv/`

- [ ] `py -3.11 -m venv .venv`; `requirements.txt`: `pandas numpy darts torch streamlit pytest matplotlib` (pin to the versions installed, so Kaggle can `pip install` the same darts).
- [ ] Verify: `.venv\Scripts\python -c "import darts, torch, streamlit; print(darts.__version__)"` prints a version.

### Task 2: Features, metrics, baseline — `app/forecasting.py`

**Interfaces (Produces):**
- `load_raw(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]` (train, meal, center)
- `REQUIRED_SALES_COLS: list[str]`; `validate_sales(df) -> list[str]` (missing columns)
- `build_panel(sales, meal, center, until_week: int | None = None) -> pd.DataFrame` — full (center, meal, week) grid from each series' first week to `until_week` (default max week); missing rows: `num_orders=0`, `is_listed=0`, price ffill (then bfill), promo flags 0; adds `discount`, `woy_sin`, `woy_cos` (period 52).
- `wmape, mae, rmse(y_true, y_pred) -> float`
- `ma_rolling_forecast(sales, weeks: list[int], k: int) -> pd.DataFrame[week, center_id, meal_id, pred]` — for each t in weeks, mean of the series' rows in (t−k, t−1]; fallback meal mean → global mean over the same window; output only for rows present in `sales` at week t, or for all known series when week t has no rows.
- `business_sim(y_true, y_pred) -> dict` (waste_units, shortage_units, waste_pct, shortage_pct, stockout_rate); prep = ceil(pred).

**Tests (`tests/test_forecasting.py`, synthetic 2 centers × 2 meals × 10 weeks):**
- `test_wmape_basic`: `wmape([10, 10], [8, 12]) == 0.2`
- `test_build_panel_fills_gaps`: a series missing week 5 gets a row with `num_orders == 0`, `is_listed == 0`, and the price of week 4.
- `test_ma_rolling_uses_only_past`: changing the actual value at week t does not change the prediction at week t; with k=2, pred(t) = mean(y[t−2], y[t−1]).
- `test_ma_unseen_series_fallback`: a new (center, meal) at week t gets the meal mean, not NaN.
- `test_business_sim`: y=[10, 10], pred=[12.2, 7] → waste 3, shortage 3, stockout_rate 0.5.
- `test_validate_sales_reports_missing`: dropping `checkout_price` → `["checkout_price"]`.

Run `.venv\Scripts\pytest tests/test_forecasting.py -v` → all PASS.

### Task 3: darts models — `app/models.py`

**Interfaces:**
- Consumes: `build_panel`.
- Produces:
  - `FUT_COVS = ["checkout_price", "base_price", "discount", "emailer_for_promotion", "homepage_featured", "is_listed", "woy_sin", "woy_cos"]`; `STATIC_COVS = ["center_type", "city_code", "region_code", "op_area", "category", "cuisine"]`
  - `make_series(panel) -> SeriesBundle` (dataclass: `keys: list[tuple]`, `target: list[TimeSeries]` (log1p), `covs: list[TimeSeries]`, `first_week: dict`), time index = integer week, static covariates attached and one-hot encoded.
  - `class Forecaster`: `__init__(kind: "lstm"|"tft", cfg: dict)`, `fit(bundle, train_end, val_end)` (fits target and covariate scalers on weeks ≤ train_end, early stopping on val), `predict_rolling(bundle, weeks: list[int]) -> DataFrame[week, center_id, meal_id, pred]` (uses `historical_forecasts(forecast_horizon=1, stride=1, retrain=False, last_points_only=True)`, inverse scale, `expm1`, clip ≥ 0), `save(dir)`, `Forecaster.load(dir)`.
  - Series shorter than `input_chunk_length` before the first forecast week: left-pad target with 0 and covs with `is_listed=0` (decision recorded in `config.json`).
- Defaults: `input_chunk_length=26`, LSTM `hidden_dim=64, n_rnn_layers=2, dropout=0.1`; TFT `hidden_size=32, lstm_layers=1, num_attention_heads=4, dropout=0.1`; batch 1024, lr 1e-3, max 30 epochs, patience 4, `random_state=42`.

**Tests (`tests/test_models.py`, synthetic 6 series × 60 weeks, 1 epoch):**
- `test_lstm_fit_predict_shape` / `test_tft_fit_predict_shape`: predicting weeks [55..60] returns 6×6 rows, no NaN, all ≥ 0.
- `test_save_load_roundtrip`: loaded model gives identical predictions.

### Task 4: Recipes, prep list, simulation in ingredients — `app/recipes.py`, `data/recipes.csv`

**Interfaces (Produces):**
- `make_sample_recipes(meal: DataFrame) -> DataFrame[meal_id, ingredient, qty_per_serving, unit]` — template per `category` (3–6 ingredients, grams/ml), with a cuisine-specific spice/sauce line; deterministic.
- `prep_list(forecast: DataFrame[meal_id, pred, ...], recipes) -> (DataFrame[meal_id, ingredient, qty, unit], missing_meals: list[int])`; servings = ceil(pred).
- `shopping_list(prep, buffer_pct: float) -> DataFrame[ingredient, unit, qty]` — summed, × (1 + buffer_pct/100).
- `ingredient_waste(actual_df, pred_df, recipes) -> dict` (waste_qty and shortage_qty per unit).
- `scripts/make_recipes.py` writes `data/recipes.csv` with a header comment-free CSV; the app labels it sample data.

**Tests (`tests/test_recipes.py`):** every meal in `meal` gets ≥ 3 rows; a pred of 2.1 servings × 100 g → 300 g; shopping list with buffer 10 multiplies by 1.1; a meal without recipes appears in `missing_meals`.

### Task 5: Pipeline + Kaggle notebook — `scripts/run_pipeline.py`, `scripts/build_notebook.py`

- `run_pipeline.main(data_dir, out_dir="artifacts", limit_series: int | None, max_epochs: int)`: load → choose MA k ∈ {1,2,3,4,6,8,12} on val (rolling) → fit LSTM, TFT → rolling predictions on test → `test_predictions.csv` (week, center_id, meal_id, actual, pred_ma, pred_lstm, pred_tft), `metrics.json` (per model: WMAPE, MAE, RMSE, business_sim, ingredient waste, waste_reduction_vs_ma; per-category WMAPE), `config.json`, saved models under `artifacts/lstm`, `artifacts/tft`, plus `meal_info.csv` / `fulfilment_center_info.csv` copies.
- `build_notebook.py` regenerates `cs461-finalproject.ipynb` (original kept as `cs461-finalproject.orig.ipynb`): `%%writefile` cells for `app/*.py`, `!pip install darts==<pinned>`, Kaggle data path, then step cells that print metrics tables, plots (val k curve, actual vs forecast total, 4 example series, waste/shortage bars), and a final cell that zips `artifacts/`.
- Verify locally: `.venv\Scripts\python scripts/run_pipeline.py --data data/raw --limit 40 --epochs 2` finishes, writes all artifacts; `python scripts/build_notebook.py` → notebook JSON loads with `nbformat.validate`.

### Task 6: Streamlit app — `app/app.py`

- Sidebar: week-1 start date (default 2024-01-01), center selector (All / ids), model selector (MA/LSTM/TFT; DL options disabled if artifacts missing), buffer % (0–50, default 0), target week picker limited to existing weeks + `last_week + 1`, shown with its date.
- Sales upload (default `data/sample_sales.csv` = last 40 weeks of the subset) validated with `validate_sales`; recipe `st.data_editor` + upload, "sample data" caption.
- Tabs: Forecast · Prep List · Shopping List (download CSV) · Model Comparison (from `metrics.json` / `test_predictions.csv`).
- Forecast for week t: build panel from uploaded sales (+ plan rows for t if given, else last price & promo 0), run the selected model's `predict_rolling([t])`; unseen series → MA fallback.
- **Test (`tests/test_app.py`, `streamlit.testing.v1.AppTest`):** app runs without exception on the sample data; Shopping List table is non-empty; uploading a CSV without `checkout_price` shows an error mentioning it.
- Verify manually: `.venv\Scripts\streamlit run app/app.py` and open it in the browser pane.
