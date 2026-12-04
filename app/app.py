"""Streamlit prototype: menu demand forecast -> prep list -> shopping list.

Run: .venv\\Scripts\\streamlit run app/app.py
"""
import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.forecasting import wmape  # noqa: E402
from app.recipes import RECIPE_COLS, prep_list, shopping_list  # noqa: E402
from app.service import (artifacts_dir, forecast_week, load_artifacts, load_sales,  # noqa: E402
                         week_options, week_to_date)

st.set_page_config(page_title="Menu Forecast & Prep List", page_icon="🍳", layout="wide")


@st.cache_resource(show_spinner="กำลังโหลดโมเดล ...")
def get_model(path: str, kind: str):
    from app.models import Forecaster
    return Forecaster.load(Path(path) / kind)


@st.cache_data(show_spinner="กำลังพยากรณ์ ...")
def cached_forecast(sales, meal, center, week, model, art_path, ma_k, ens_weight=0.5):
    if model == "ens":
        f = [get_model(art_path, "lstm"), get_model(art_path, "tft")]
    else:
        f = get_model(art_path, model) if model != "ma" else None
    return forecast_week(sales, meal, center, week, model, f, ma_k, ens_weight)


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


A = load_artifacts()
st.title("🍳 พยากรณ์ยอดสั่งรายเมนู & รายการวัตถุดิบที่ควรเตรียม")
if not A["ok"]:
    st.error(f"ไม่พบโฟลเดอร์ผลลัพธ์จากการเทรน (`{artifacts_dir()}`) — "
             "รัน notebook บน Kaggle แล้วแตก `artifacts.zip` ไว้ที่โฟลเดอร์ `artifacts/` ของโปรเจกต์")
    st.stop()
meal_info, center_info = A["meal"], A["center"]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("ตั้งค่า")
    up = st.file_uploader("อัปโหลดยอดขาย (CSV แบบ train.csv)", type="csv",
                          help="คอลัมน์: week, center_id, meal_id, checkout_price, base_price, "
                               "emailer_for_promotion, homepage_featured, num_orders\n\n"
                               "ใส่แถวของสัปดาห์ถัดไปโดยเว้น num_orders ว่าง เพื่อระบุแผนราคา/โปรโมชัน")
    sales, err = load_sales(up if up is not None else A["sample_sales"])
    if err:
        st.error(err)
        st.stop()
    st.caption("ใช้ไฟล์ที่อัปโหลด" if up is not None else "ใช้ข้อมูลตัวอย่าง (40 สัปดาห์ล่าสุด)")

    week1 = st.date_input("วันที่เริ่มของสัปดาห์ที่ 1", dt.date(2024, 1, 1),
                          help="ข้อมูลไม่มีวันที่จริง จึงแปลงเลขสัปดาห์เป็นวันที่จากค่านี้")
    weeks = week_options(sales)
    last_actual = int(sales.loc[sales.num_orders.notna(), "week"].max())
    week = st.selectbox(
        "สัปดาห์ที่จะพยากรณ์", weeks, index=len(weeks) - 1,
        format_func=lambda w: f"สัปดาห์ {w} · {week_to_date(w, week1):%d %b %Y}"
                              + (" (ถัดไป)" if w > last_actual else " (ย้อนหลัง)"))

    labels = {"MA": "ma", "LSTM": "lstm", "TFT": "tft", "LSTM+TFT": "ens"}
    available = ["MA"] + [k for k, v in labels.items() if v in A["models"]]
    if {"lstm", "tft"} <= set(A["models"]):
        available.append("LSTM+TFT")
    model_label = st.selectbox("โมเดล", available, index=len(available) - 1, key="model",
                               help="MA = ค่าเฉลี่ยเคลื่อนที่ (baseline)")
    model = labels[model_label]

    centers = sorted(sales.center_id.unique())
    chosen = st.multiselect("สาขา (เว้นว่าง = ทุกสาขา)", centers)
    buffer_pct = st.slider("เผื่อวัตถุดิบ (safety buffer %)", 0, 50, 0)

# ---------------------------------------------------------------- recipes
t_fc, t_prep, t_shop, t_rec, t_cmp = st.tabs(
    ["📈 พยากรณ์รายเมนู", "🔪 Prep List", "🛒 Shopping List", "📖 สูตรอาหาร", "📊 เปรียบเทียบโมเดล"])

with t_rec:
    st.warning("สูตรอาหารชุดเริ่มต้นเป็น **ข้อมูลสมมติ** สร้างจากประเภทและสไตล์อาหารของแต่ละเมนู — "
               "แก้ไขในตาราง หรืออัปโหลดสูตรจริงของร้าน")
    rec_up = st.file_uploader("อัปโหลดสูตรอาหาร (CSV: meal_id, ingredient, qty_per_serving, unit)", type="csv")
    base_rec = A["recipes"]
    if rec_up is not None:
        r = pd.read_csv(rec_up)
        miss = [c for c in RECIPE_COLS if c not in r.columns]
        if miss:
            st.error("ไฟล์สูตรอาหารขาดคอลัมน์: " + ", ".join(miss))
        else:
            base_rec = r[RECIPE_COLS]
    recipes = st.data_editor(base_rec, num_rows="dynamic", width="stretch", key="recipes")
    st.download_button("ดาวน์โหลดสูตรอาหาร (CSV)", csv_bytes(recipes), "recipes.csv")

# ---------------------------------------------------------------- forecast
fc = cached_forecast(sales, meal_info, center_info, week, model, str(A["path"]), A["ma_k"], A["ens_weight"])
if chosen:
    fc = fc[fc.center_id.isin(chosen)]
fc = fc.merge(meal_info[["meal_id", "category", "cuisine"]], on="meal_id", how="left")
backtest = fc["actual"].notna().any()

with t_fc:
    date = week_to_date(week, week1)
    st.subheader(f"สัปดาห์ {week} ({date:%d %b %Y} – {date + dt.timedelta(days=6):%d %b %Y}) · โมเดล {model_label}")
    c1, c2, c3 = st.columns(3)
    c1.metric("ยอดพยากรณ์รวม (จาน)", f"{fc.pred.sum():,.0f}")
    c2.metric("จำนวนสาขา × เมนู", f"{len(fc):,}")
    if backtest:
        has = fc.actual.notna()
        c3.metric("WMAPE สัปดาห์นี้ (เทียบยอดจริง)", f"{wmape(fc.actual[has], fc.pred[has]) * 100:.1f}%")
    else:
        c3.metric("ยอดจริง", "ยังไม่เกิดขึ้น")
    if (fc.source == "MA").any() and model != "ma":
        st.info(f"{(fc.source == 'MA').sum()} รายการเป็นสาขา/เมนูที่โมเดลไม่เคยเห็น — ใช้ค่าเฉลี่ยเคลื่อนที่แทน")

    by_meal = (fc.groupby(["meal_id", "category", "cuisine"], as_index=False)
               .agg(forecast=("pred", "sum"), actual=("actual", "sum"))
               .sort_values("forecast", ascending=False))
    if not backtest:
        by_meal = by_meal.drop(columns="actual")
    st.dataframe(by_meal.round(0), width="stretch", hide_index=True)
    with st.expander("รายละเอียดราย สาขา × เมนู"):
        st.dataframe(fc.round(1), width="stretch", hide_index=True)
    st.download_button("ดาวน์โหลดผลพยากรณ์ (CSV)", csv_bytes(fc), f"forecast_week{week}.csv")

# ---------------------------------------------------------------- prep / shopping
M = A["metrics"]
factor = float(M["models"].get(model, {}).get("prep_factor", 1.0)) if M else 1.0
prep, missing = prep_list(fc[["center_id", "meal_id"]].assign(pred=fc["pred"] * factor), recipes)
with t_prep:
    if missing:
        st.warning("เมนูที่ยังไม่มีสูตรอาหาร (ไม่ถูกนับในรายการวัตถุดิบ): " + ", ".join(map(str, missing)))
    st.caption(f"ปริมาณ = ceil({factor:.3f} × ยอดพยากรณ์ของแต่ละสาขา) × ปริมาณต่อจาน · "
               "ตัวคูณเผื่อของเลือกจากชุด validation ให้ของขาดไม่มากกว่าวิธีค่าเฉลี่ย (MA)")
    prep_view = (prep.groupby(["meal_id", "ingredient", "unit"], as_index=False)
                 .agg(servings=("servings", "sum"), qty=("qty", "sum")))
    st.dataframe(prep_view.round(1), width="stretch", hide_index=True)
    st.download_button("ดาวน์โหลด Prep List (CSV)", csv_bytes(prep_view), f"prep_list_week{week}.csv")

with t_shop:
    shop = shopping_list(prep, buffer_pct)
    st.caption(f"รวมวัตถุดิบทุกเมนู{' ทุกสาขา' if not chosen else ' ของสาขาที่เลือก'}"
               f" · เผื่อ {buffer_pct}%")
    st.dataframe(shop.round(1), width="stretch", hide_index=True)
    st.download_button("ดาวน์โหลด Shopping List (CSV)", csv_bytes(shop), f"shopping_list_week{week}.csv")

# ---------------------------------------------------------------- comparison
with t_cmp:
    if not M:
        st.info("ยังไม่มีผลประเมิน (metrics.json)")
    else:
        from app.pipeline import bk, levels_table, model_name, summary_table
        sp = M["split"]
        st.subheader(f"ชุดทดสอบ สัปดาห์ {sp['val_end'] + 1}–{sp['test_end']} · พยากรณ์ล่วงหน้า 1 สัปดาห์ · "
                     f"{M['n_series']:,} series")
        st.dataframe(summary_table(M), width="stretch", hide_index=True)
        st.caption("WMAPE / MAE / RMSE วัดจากยอดพยากรณ์ตรง ๆ · คอลัมน์ waste / shortage / stock-out "
                   "คิดจากการเตรียม ceil(prep factor × พยากรณ์)")
        ma_short = M["models"]["ma"]["business"]["shortage_units"]
        lv = levels_table(M, A["test"]) if A["test"] is not None or "wmape_levels" in M else None
        if lv is not None:
            st.markdown("**WMAPE (%) ตามระดับที่วัด** — รวมยอดพยากรณ์และยอดจริงในระดับนั้นต่อสัปดาห์ก่อนคิด WMAPE")
            st.dataframe(lv, width="stretch")
        for m in [x for x in M["models"] if x != "ma"]:
            e = M["models"][m]
            w, red = e["test"]["WMAPE"] * 100, e["waste_reduction_vs_ma"] * 100
            ok_w, ok_r = w <= 20, red >= 20
            ok_s = e[bk(e)]["shortage_units"] <= ma_short
            meal_w = lv.loc["meal (all centers)", model_name(m, M)] if lv is not None else float("nan")
            st.markdown(f"**{model_name(m, M)}** — WMAPE สาขา×เมนู {w:.2f}% {'✅' if ok_w else '❌'} · "
                        f"รายเมนูรวมทุกสาขา {meal_w:.2f}% {'✅' if meal_w <= 20 else '❌'} (เป้า ≤ 20%) · "
                        f"ลดของเตรียมเกิน {red:.1f}% {'✅' if ok_r else '❌'} (เป้า ≥ 20%) · "
                        f"ของขาด {'ไม่เพิ่มขึ้น ✅' if ok_s else 'เพิ่มขึ้นเทียบ MA ⚠️'}")
        if A["test"] is not None and not all(f"pred_{m}" in A["test"].columns for m in M["models"]):
            st.caption("กราฟรายสัปดาห์ซ่อนไว้: test_predictions.csv ไม่ตรงกับรอบของ metrics.json")
        elif A["test"] is not None:
            t = A["test"]
            cols = ["actual"] + [c for c in t.columns if c.startswith("pred_")]
            agg = t.groupby("week")[cols].sum()
            st.line_chart(agg, x_label="week", y_label="orders (sum of all series)")
        b = pd.DataFrame({model_name(k, M): {"เตรียมเกิน (จาน)": v[bk(v)]["waste_units"],
                                      "เตรียมขาด (จาน)": v[bk(v)]["shortage_units"]}
                          for k, v in M["models"].items()}).T
        st.bar_chart(b, stack=False)
