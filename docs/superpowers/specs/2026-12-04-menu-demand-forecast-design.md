# Design: พยากรณ์ยอดสั่งรายเมนู + Prep/Shopping List (CS461 Final Project)

วันที่: 2026-12-04

## 1. เจตนาและเหตุผล

ร้าน/ครัวกลางเตรียมวัตถุดิบด้วยค่าเฉลี่ยย้อนหลัง ทำให้เตรียมเกิน (ของเหลือทิ้ง) ราว 28% ของยอดจริง
โปรเจกต์นี้สร้างโมเดล Deep Learning พยากรณ์ยอดสั่งรายเมนูของแต่ละสาขาล่วงหน้า 1 สัปดาห์
แล้วแปลงเป็นรายการวัตถุดิบที่ควรเตรียม เพื่อพิสูจน์ว่าลดของเหลือได้จริง

## 2. เป้าหมาย / ไม่ใช่เป้าหมาย / สิ่งที่ถือว่าล้มเหลว

**เป้าหมาย**
- LSTM และ TFT (ไลบรารี darts) พยากรณ์ `num_orders` ราย (center_id × meal_id) แบบ 1-week rolling
- WMAPE ≤ 20% บนชุดทดสอบ (สัปดาห์ 136–145) วัดที่ระดับ center × meal
- เปรียบเทียบ 3 โมเดล: Moving Average, LSTM, TFT ด้วย WMAPE / MAE / RMSE
- Business simulation: ปริมาณเตรียมเกินของโมเดลที่ดีที่สุดลดลง ≥ 20% เทียบ MA
- แอป Streamlit: เลือกสัปดาห์/วันที่, อัปโหลดยอดขาย, แก้ไขสูตรอาหาร → พยากรณ์รายเมนู + Prep List + Shopping List

**ไม่ใช่เป้าหมาย**
- horizon 10 สัปดาห์, การ deploy ขึ้น cloud, ระบบล็อกอิน, จัดการสต็อกแบบเต็ม
- ส่งผลขึ้น Kaggle leaderboard

**สิ่งที่ถือว่าล้มเหลวแม้ตัวเลขผ่าน**
- ลด waste ด้วยการพยากรณ์ต่ำเกินอย่างเป็นระบบ → ต้องรายงาน shortage และ stock-out rate คู่กันเสมอ
  และ shortage ของโมเดลต้องไม่สูงกว่า MA
- data leakage (ใช้ยอดจริงของสัปดาห์ที่พยากรณ์ หรือ fit scaler/tune บน test)
- ปรับตัวเลขเพื่อให้ถึงเป้า: ถ้า WMAPE ไม่ถึง 20% ให้รายงานตามจริง

## 3. ข้อจำกัด

- ข้อมูล: Kaggle "Food Demand Forecasting" (`train.csv`, `meal_info.csv`, `fulfilment_center_info.csv`)
  145 สัปดาห์, 77 สาขา × 51 เมนู ≈ 3,500 series ไม่มีวันที่จริง ไม่มีข้อมูลวัตถุดิบ
- เทรนบน Kaggle Notebook (GPU) เครื่อง local มีแค่ Python 3.14 ไม่มีแพ็กเกจ
- แบ่งข้อมูลตาม notebook เดิม: train ≤ 125, val 126–135, test 136–145

## 4. แนวทางที่พิจารณา (Approaches)

| ทางเลือก | ข้อดี | ข้อเสีย | ผล |
|---|---|---|---|
| **A: เทรนบน Kaggle + Streamlit local โหลดโมเดลที่เซฟไว้** | GPU ฟรี, ข้อมูลอยู่ที่นั่น, แอปแค่ inference | ต้องย้ายไฟล์โมเดลลงเครื่อง | **เลือก** |
| B: ทำทั้งหมดบนเครื่อง local | ที่เดียวจบ | TFT บน CPU ช้ามาก, Python 3.14 อาจไม่รองรับ | ไม่เลือก |

| ไลบรารี | ข้อดี | ข้อเสีย | ผล |
|---|---|---|---|
| **darts** (`RNNModel` LSTM + `TFTModel`) | API เดียวกัน เปรียบเทียบยุติธรรม, global model, future covariates | interpretability น้อยกว่า | **เลือก** |
| pytorch-forecasting | TFT ต้นฉบับ, attention plot | LSTM ต้องเขียนเอง โค้ดเยอะ | ไม่เลือก |

Horizon: ผู้ใช้เลือก **1-week rolling** (แทน 10 สัปดาห์) เพราะ 10 สัปดาห์ระดับ center×meal แทบเป็นไปไม่ได้ที่ ≤ 20%
และ 1 สัปดาห์ตรงกับรอบสั่งของจริงของครัว

## 5. การออกแบบ

### 5.1 Pipeline ข้อมูล (Kaggle notebook)
- 1 series = (center_id, meal_id) ความถี่รายสัปดาห์ สัปดาห์ที่ไม่มีแถว → `num_orders = 0`
  ราคา forward-fill, promo = 0 และเพิ่ม covariate `is_listed` (1 ถ้ามีแถวจริง)
- **ประเมินผลเฉพาะแถวที่มีอยู่จริง** ในช่วง test (แบบเดียวกับ baseline เดิม)
- Target: `log1p(num_orders)` แล้ว `Scaler` (fit บน train เท่านั้น) ย้อนกลับก่อนคำนวณ metric, clip ≥ 0
- Future covariates (รู้ล่วงหน้า): checkout_price, base_price, discount = 1 − checkout/base,
  emailer_for_promotion, homepage_featured, is_listed, week-of-year (sin/cos)
- Static covariates (TFT): center_type, city_code, region_code, op_area, category, cuisine
  (RNNModel ไม่รองรับ static → ใส่เฉพาะ future covariates)
- Series ที่มีประวัติสั้นกว่า input_chunk_length: pad ศูนย์ด้านหน้า หรือใช้ fallback MA (builder เลือก บันทึกไว้)

### 5.2 โมเดล
- **Baseline MA(k)**: rolling 1 สัปดาห์ = ค่าเฉลี่ย k สัปดาห์ล่าสุดก่อนสัปดาห์ t (เฉพาะสัปดาห์ที่มีข้อมูล)
  fallback: ค่าเฉลี่ยเมนู → ค่าเฉลี่ยรวม เลือก k บน val ใหม่ (ไม่ใช่ k=12 จากแบบ 10 สัปดาห์)
- **LSTM**: `RNNModel(model="LSTM")` global, output 1 ก้าว
- **TFT**: `TFTModel` global, output_chunk_length = 1
- ทั้งสอง: early stopping บน val, seed คงที่, tuning hyperparameter บน val เท่านั้น (ช่วงเล็กๆ ไม่ต้อง grid ใหญ่)
- พยากรณ์ test ด้วย `historical_forecasts(forecast_horizon=1, stride=1, retrain=False)`
  ใช้ยอดจริงถึงสัปดาห์ t−1 เท่านั้น

### 5.3 การประเมินผล
- WMAPE (หลัก), MAE, RMSE บน test แยกทั้ง 3 โมเดล + แยกตาม category
- กราฟ actual vs forecast รวมทุก series และตัวอย่าง 3–4 series

### 5.4 Business simulation
- เตรียมตาม forecast (ปัดขึ้นเป็นจำนวนเต็ม) เทียบยอดจริงรายแถว
- waste = Σ max(prep − actual, 0); shortage = Σ max(actual − prep, 0); stock-out rate
- คิดทั้งหน่วย "จาน" และ "กรัมวัตถุดิบ" (ผ่าน recipes.csv)
- เกณฑ์: waste_reduction = (waste_MA − waste_model) / waste_MA ≥ 20% พร้อมแสดง shortage ของทุกโมเดล

### 5.5 Artifacts ที่ export จาก Kaggle
`artifacts/`: โมเดล darts (`.pt` + ckpt) ของ LSTM และ TFT, scaler (pickle), `test_predictions.csv`
(week, center_id, meal_id, actual, pred_ma, pred_lstm, pred_tft), `metrics.json`, `config.json` (k, chunk length, features)

### 5.6 สูตรอาหาร
- `data/recipes.csv`: meal_id, ingredient, qty_per_serving, unit
- สร้างชุดตัวอย่างจาก category × cuisine ของ 51 เมนู (template 3–6 วัตถุดิบต่อเมนู)
  ระบุชัดในแอปและรายงานว่าเป็น **ข้อมูลสมมติ**

### 5.7 แอป Streamlit (local)
- **Sidebar**: วันที่เริ่มของสัปดาห์ 1 (ค่าเริ่มต้นกำหนดได้ → map week ↔ วันที่), เลือกสัปดาห์/วันที่ที่จะพยากรณ์,
  เลือกสาขา (หรือทุกสาขา), เลือกโมเดล (MA / LSTM / TFT), safety buffer % (ค่าเริ่มต้น 0)
- **อัปโหลดยอดขาย**: CSV schema เดียวกับ train.csv (มีไฟล์ตัวอย่างในโปรเจกต์)
  ถ้ามีแถวของสัปดาห์เป้าหมายที่ไม่มี num_orders (แผนราคา/โปรโมชัน) ใช้เป็น covariate
  ไม่มี → ใช้ราคาล่าสุด, promo = 0
- **สูตรอาหาร**: `st.data_editor` บน recipes.csv + อัปโหลดแทนได้
- **ผลลัพธ์ (tabs)**:
  1. Forecast รายเมนู (ชื่อเมนู/category, ยอดพยากรณ์)
  2. Prep List: เมนู × วัตถุดิบ × ปริมาณ
  3. Shopping List: รวมตามวัตถุดิบ (+buffer) ปุ่มดาวน์โหลด CSV
  4. Model Comparison: ตาราง metric + กราฟ business sim จาก `test_predictions.csv`/`metrics.json`
- Inference บน CPU โหลดโมเดลจาก `artifacts/` (cache ด้วย `st.cache_resource`)

### 5.8 โครงสร้างไฟล์
```
cs461/
  cs461-finalproject.ipynb      # notebook บน Kaggle (ขยายจากเดิม, แก้ cell 8 ที่ใช้ test_pred ก่อนสร้าง)
  data/recipes.csv, data/sample_sales.csv
  artifacts/                    # ดาวน์โหลดจาก Kaggle output
  app/app.py, app/forecasting.py, app/recipes.py
  requirements.txt
```
`forecasting.py` เก็บ feature engineering ที่ใช้ร่วมกันทั้ง notebook และแอป (คัดลอกเข้า notebook หรือแนบเป็น Kaggle utility script)

## 6. สิ่งที่ปล่อยให้ builder ตัดสิน
- Hyperparameter (input_chunk_length 12–26, hidden size, dropout, epochs, batch size)
- วิธีจัดการ series ประวัติสั้น, ค่าเริ่มต้นของวันที่สัปดาห์ 1
- Python local: ถ้า darts/torch ติดตั้งบน 3.14 ไม่ได้ ใช้ venv Python 3.11/3.12 (เช่นผ่าน `uv`) และเวอร์ชัน darts/torch ให้ตรงกับ Kaggle เพื่อโหลดโมเดลได้
- รายละเอียดหน้าตาแอป

## 7. ความเสี่ยง
- WMAPE ≤ 20% ไม่การันตีแม้ 1 สัปดาห์ → รายงานตามจริงถ้าไม่ถึง
- เวอร์ชัน darts/torch บน Kaggle กับ local ไม่ตรงกัน → pin เวอร์ชันใน requirements.txt
- ผู้ใช้ต้องรัน notebook บน Kaggle เอง (Claude รันบน Kaggle ไม่ได้) แล้วดาวน์โหลด `artifacts/` มาวางในโปรเจกต์
