"""Generate cs461-finalproject.ipynb for Kaggle by inlining app/*.py with %%writefile.

Run: python scripts/build_notebook.py
The original notebook is kept once as cs461-finalproject.orig.ipynb.
"""
import shutil
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "cs461-finalproject.ipynb"
ORIG = ROOT / "cs461-finalproject.orig.ipynb"
MODULES = ["__init__.py", "forecasting.py", "models.py", "recipes.py", "pipeline.py"]


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def build():
    if NB.exists() and not ORIG.exists():
        shutil.copy(NB, ORIG)
    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8").split()
    darts_pin = next(r for r in reqs if r.startswith("darts"))

    cells = [md("""
# CS461 Final Project — พยากรณ์ยอดสั่งรายเมนู (1-week rolling) + Prep List

* ข้อมูล: Kaggle *Food Demand Forecasting* — 1 series = 1 สาขา × 1 เมนู, รายสัปดาห์
* แบ่งข้อมูล: train ≤ 125, validation 126–135, test 136–145
* พยากรณ์ **ล่วงหน้า 1 สัปดาห์แบบ rolling**: สัปดาห์ t ใช้ยอดจริงถึง t−1 เท่านั้น
  (ราคา/โปรโมชันของสัปดาห์ t ถือว่ารู้ล่วงหน้า)
* โมเดล: Moving Average (baseline), LSTM, TFT (ไลบรารี darts)
  และค่าเฉลี่ยถ่วงน้ำหนักของทั้งสอง (**LSTM+TFT ensemble**, น้ำหนักเลือกจาก validation)
  ยอดสั่ง **scale แยกตามแต่ละ series** และถ่วงน้ำหนัก L1 loss ตามปริมาณขาย (= L1 บนยอดจริง ซึ่งตรงกับ WMAPE)
* เป้าหมาย: WMAPE ≤ 20% บน test และลดวัตถุดิบเตรียมเกิน ≥ 20% เทียบ MA
  โดย **ของขาดต้องไม่มากกว่า MA** (เลือกตัวคูณเผื่อของจากชุด validation เท่านั้น)

> โค้ดทั้งหมดอยู่ในแพ็กเกจ `app/` (เขียนไฟล์ด้วย `%%writefile` ด้านล่าง) — ชุดเดียวกับที่แอป Streamlit ใช้
> **เปิด GPU** ใน Settings → Accelerator ก่อนรัน
"""),
             code(f"!pip install -q {darts_pin}\n"
                  "import darts, torch, pandas, sklearn\n"
                  "print('darts', darts.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available(),\n"
                  "      '| pandas', pandas.__version__, '| sklearn', sklearn.__version__)"),
             md("## 1) โค้ดของโปรเจกต์ (`app/`)"),
             code("import os\nos.makedirs('app', exist_ok=True)")]
    for m in MODULES:
        src = (ROOT / "app" / m).read_text(encoding="utf-8")
        cells.append(code(f"%%writefile app/{m}\n{src}"))

    cells += [
        md("## 2) หาไฟล์ข้อมูล"),
        code("""
import os
DATA_DIR = None
for root, _, files in os.walk('/kaggle/input'):
    if 'train.csv' in files and 'meal_info.csv' in files:
        DATA_DIR = root
print('DATA_DIR =', DATA_DIR)
"""),
        md("""
## 3) เทรน + ประเมินผล
* เลือก k ของ Moving Average บน validation (rolling 1 สัปดาห์)
* เทรน LSTM และ TFT (early stopping บน validation) แล้วพยากรณ์ test แบบ rolling
* series ที่โมเดลไม่เคยเห็นตอนเทรน → ใช้ค่า MA แทน
* ใช้ GPU 1 ตัว, early stopping (patience 5, สูงสุด 60 epochs) และแถบความคืบหน้าแสดงทุก epoch
* **แก้ตาม Challenges ของรอบก่อน** (ดูผลก่อน/หลังในหัวข้อ 4.1)
  1. ไม่รู้บริบทโปรโมชัน/ราคา → เพิ่ม covariates `price_change` (ราคาเทียบสัปดาห์ก่อน),
     `rel_price` (ราคาเทียบเมนูเดียวกันสาขาอื่น), `cat_promo_share` (สัดส่วนเมนูอื่นในหมวดเดียวกันที่จัดโปร)
  2. พยากรณ์เอียง (bias) → คูณค่าพยากรณ์ด้วย **bias factor** (0.85–1.15) ที่ทำให้ WMAPE บน validation ต่ำสุด
  3–4. เมนูยอดสูงพลาดมาก / ความแม่นยำแกว่งรายสัปดาห์ → ensemble แบบถ่วงน้ำหนัก (เลือกน้ำหนักจาก validation)
  ทุกค่าเลือกจาก validation เท่านั้น ชุดทดสอบไม่ถูกใช้ในการปรับ
"""),
        code("""
import sys
# drop app modules cached from an earlier run in this session, so the files written above are used
for name in [n for n in sys.modules if n == 'app' or n.startswith('app.')]:
    del sys.modules[name]
import app.pipeline as P
res = P.run(DATA_DIR, 'artifacts', max_epochs=60, cfg={'progress': True})
metrics, test = res['metrics'], res['test']
"""),
        md("""
### Learning curves (loss / accuracy ต่อ epoch)
* **loss** = L1 loss ถ่วงน้ำหนักตามปริมาณขาย (ค่าที่โมเดลใช้เทรนจริง) — train เทียบ validation
* งานนี้เป็นการพยากรณ์ตัวเลข (regression) จึงไม่มี accuracy แบบ classification
  เราใช้ **accuracy = 100 − WMAPE** แทน โดย WMAPE ต่อ epoch ประมาณจาก loss
  (loss ÷ ค่าเฉลี่ยยอดสั่งที่ถ่วงน้ำหนักแบบเดียวกัน) — ค่าจริงของ validation ดูได้จากตารางเปรียบเทียบ
* เส้นแนวตั้งประ = epoch ที่ validation loss ต่ำสุด (early stopping หยุดหลังจากนั้น patience epoch)
"""),
        code("""
import matplotlib.pyplot as plt
import pandas as pd
hist = res['history']
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
for col, kind in enumerate(['lstm', 'tft']):
    h = hist[kind]
    best = int(h.val_loss.idxmin()) + 1
    ax = axes[0, col]
    ax.plot(h.epoch, h.train_loss, 'o-', label='train loss')
    ax.plot(h.epoch, h.val_loss, 's-', label='validation loss')
    ax.set(title=f'{kind.upper()} - loss (L1, volume-weighted)', xlabel='epoch', ylabel='loss')
    ax = axes[1, col]
    if 'val_accuracy' in h:
        ax.plot(h.epoch, h.train_accuracy, 'o-', label='train accuracy')
        ax.plot(h.epoch, h.val_accuracy, 's-', label='validation accuracy')
        ax.set(title=f'{kind.upper()} - accuracy = 100 - WMAPE (approx.)', xlabel='epoch', ylabel='%')
    for ax in axes[:, col]:
        ax.axvline(best, color='grey', ls=':', label=f'best epoch {best}')
        ax.legend()
plt.tight_layout()
os.makedirs('artifacts/report', exist_ok=True)
fig.savefig('artifacts/report/fig_learning_curves.png', dpi=150, bbox_inches='tight'); plt.show()
for kind, h in hist.items():
    h.round(5).to_csv(f'artifacts/report/history_{kind}.csv', index=False)

train_summary = pd.DataFrame({P.model_name(k): {
    'epochs run': v['epochs'], 'best epoch': v['best_epoch'],
    'best val loss': round(v['best_val_loss'], 4),
    'val accuracy at best (%)': round(hist[k].val_accuracy.iloc[v['best_epoch'] - 1], 2)
        if 'val_accuracy' in hist[k] else None,
    'train time (s)': v['seconds_fit'], 'train + predict (s)': v['seconds_total'],
    'params': sum(p.numel() for p in __import__('torch').load(f'artifacts/{k}/model.pt.ckpt',
                  map_location='cpu', weights_only=False)['state_dict'].values())
        if os.path.exists(f'artifacts/{k}/model.pt.ckpt') else None}
    for k, v in metrics['training'].items()}).T
train_summary.to_csv('artifacts/report/table5_2_training.csv')
train_summary
"""),
        md("## 4) เปรียบเทียบโมเดล"),
        code("P.summary_table(metrics)"),
        md("""
### WMAPE ตามระดับที่วัด
รวมยอดพยากรณ์และยอดจริงในระดับนั้นต่อสัปดาห์ก่อนคิด WMAPE
* **สาขา × เมนู** = ระดับละเอียดที่สุด (แต่ละแถวของข้อมูล)
* **เมนู รวมทุกสาขา** = ระดับที่ใช้สั่งวัตถุดิบ / shopping list ของครัวกลาง
"""),
        code("P.levels_table(metrics)"),
        code("""
import matplotlib.pyplot as plt
plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': 0.3})
kc = res['k_curve'].sort_values('k')
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(kc.k, kc.WMAPE * 100, marker='o')
ax.set(xlabel='k (weeks)', ylabel='val WMAPE (%)', title=f"Moving average window (best k={metrics['ma_k']})")
plt.tight_layout(); plt.show()
"""),
        code("""
PRED = ['actual', 'pred_ma', 'pred_lstm', 'pred_tft', 'pred_ens']
STYLE = ['k-o', '--', '-.', '-s', '-^']
agg = test.groupby('week')[PRED].sum()
ax = agg.plot(figsize=(9, 4), style=STYLE)
ax.set(ylabel='total orders', title='Actual vs forecast (sum over all series, test weeks)')
plt.tight_layout(); os.makedirs('artifacts/report', exist_ok=True)
ax.figure.savefig('artifacts/report/fig5_1_weekly_total.png', dpi=150, bbox_inches='tight'); plt.show()

top = test.groupby(['center_id', 'meal_id']).actual.sum().nlargest(4).index
fig, axes = plt.subplots(2, 2, figsize=(11, 6))
for ax, (c, m) in zip(axes.ravel(), top):
    s = test[(test.center_id == c) & (test.meal_id == m)].set_index('week')
    s[PRED].plot(ax=ax, legend=False, style=STYLE)
    ax.set_title(f'center {c} / meal {m}')
axes[0, 0].legend(); plt.tight_layout()
fig.savefig('artifacts/report/fig5_2_top_series.png', dpi=150, bbox_inches='tight'); plt.show()
"""),
        code("""
import pandas as pd
cat = pd.DataFrame({P.model_name(m, metrics): pd.Series(e['wmape_by_category']) * 100
                    for m, e in metrics['models'].items()})
ax = cat.sort_values('TFT').plot.barh(figsize=(8, 6))
ax.axvline(20, color='red', ls='--', label='target 20%'); ax.legend()
ax.set(xlabel='test WMAPE (%)', title='WMAPE by meal category'); plt.tight_layout(); plt.show()
"""),
        md("""
### 4.1 Challenges: ก่อนแก้ (รอบที่ 3) เทียบหลังแก้ (รอบนี้)
| Challenge | ตัววัด |
|---|---|
| 1. ห่างจากเป้า WMAPE ≤ 20% | test WMAPE − 20 (จุด) |
| 2. พยากรณ์เอียง (เกิน/ขาด) | bias % = ยอดพยากรณ์รวม ÷ ยอดจริงรวม − 1 |
| 3. เมนูยอดสูงพลาดมาก | RMSE ÷ MAE (ยิ่งสูง = error กระจุกที่แถวใหญ่) และ WMAPE ของกลุ่มอนุกรมใหญ่สุด (Q4) |
| 4. ความแม่นยำแกว่งรายสัปดาห์ | WMAPE รายสัปดาห์ ต่ำสุด–สูงสุด |
"""),
        code("""
import numpy as np
# รอบที่ 3 (ก่อนแก้) จาก output ของ notebook รอบก่อน: test WMAPE, MAE, RMSE, bias %
BEFORE = {'ma': (38.20, 86.84, 160.46, 10.26), 'lstm': (27.80, 63.19, 112.16, -0.58),
          'tft': (26.81, 60.93, 102.71, -5.52), 'ens': (26.80, 60.93, 104.83, -3.05)}

def _wm(a, p):
    return np.abs(a - p).sum() / np.abs(a).sum() * 100

vol = test.groupby(['center_id', 'meal_id']).actual.sum()
big = vol[vol >= vol.quantile(0.75)].index
tbig = test.set_index(['center_id', 'meal_id']).loc[big].reset_index()
rows = []
for m in ['ma', 'lstm', 'tft', 'ens']:
    e, col = metrics['models'][m], f'pred_{m}'
    wk = test.groupby('week').apply(lambda g: _wm(g.actual, g[col]), include_groups=False)
    w0, mae0, rmse0, b0 = BEFORE[m]
    rows.append({'model': P.model_name(m, metrics),
                 '1 gap to 20% before': round(w0 - 20, 2),
                 '1 gap to 20% after': round(e['test']['WMAPE'] * 100 - 20, 2),
                 '2 bias % before': b0, '2 bias % after': round(e['bias_pct'] * 100, 2),
                 '3 RMSE/MAE before': round(rmse0 / mae0, 2),
                 '3 RMSE/MAE after': round(e['test']['RMSE'] / e['test']['MAE'], 2),
                 '3 WMAPE Q4 series after': round(_wm(tbig.actual, tbig[col]), 2),
                 '4 weekly WMAPE range after': f'{wk.min():.1f}-{wk.max():.1f}'})
challenges = pd.DataFrame(rows).set_index('model')
print('bias factor (validation):', {k: v['bias_factor'] for k, v in metrics['training'].items()},
      '| ensemble weight of LSTM:', metrics['ens_weight'])
os.makedirs('artifacts/report', exist_ok=True)
challenges.to_csv('artifacts/report/challenges_before_after.csv')
challenges.T
"""),
        md("""
## 5) จำลองผลทางธุรกิจ
เตรียม `ceil(prep factor × พยากรณ์)` จานต่อสาขา×เมนู×สัปดาห์ เทียบยอดจริง
* **prep factor** ของแต่ละโมเดลเลือกจาก **validation** = ค่าน้อยที่สุดที่ทำให้ของขาดไม่มากกว่า MA
  (MA ใช้ factor 1) → เทียบของเตรียมเกินได้อย่างยุติธรรม ไม่ใช่ลดของเหลือด้วยการเตรียมน้อยลง
* **waste** = เตรียมเกิน, **shortage** = เตรียมขาด, stock-out rate = สัดส่วนแถวที่ของไม่พอ
* วัตถุดิบคำนวณจากสูตรอาหาร **ตัวอย่าง (สมมติ)** ใน `recipes.csv`
"""),
        code("""
names = {m: P.model_name(m, metrics) for m in metrics['models']}
b = pd.DataFrame({names[m]: e[P.bk(e)] for m, e in metrics['models'].items()}).T
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
b[['waste_units', 'shortage_units']].plot.bar(ax=axes[0], color=['orange', 'tomato'], rot=0)
axes[0].set(title='servings over / under prepared', ylabel='servings')
(b[['waste_pct', 'shortage_pct', 'stockout_rate']] * 100).plot.bar(ax=axes[1], rot=0)
axes[1].set(title='% of demand / % of rows', ylabel='%')
plt.tight_layout(); plt.show()

ing = pd.DataFrame({names[m]: {u: v['waste'] for u, v in e['ingredients'].items()}
                    for m, e in metrics['models'].items()})
print('Over-prepared ingredients (sample recipes, calibrated prep):'); print(ing.round(0).to_string())
"""),
        code("""
print('Targets (test set, weeks %d-%d)' % (metrics['split']['val_end'] + 1, metrics['split']['test_end']))
ma_short = metrics['models']['ma']['business']['shortage_units']
lv = metrics['wmape_levels']
for m in ['lstm', 'tft', 'ens']:
    e = metrics['models'][m]
    w, red = e['test']['WMAPE'] * 100, e['waste_reduction_vs_ma'] * 100
    wm = lv['meal (all centers)'][m]
    ok_s = e['business_calibrated']['shortage_units'] <= ma_short
    print(f"{P.model_name(m):8s} WMAPE center x meal {w:6.2f}% -> {'PASS' if w <= 20 else 'NOT MET'} (<= 20%)   bias {e['bias_pct'] * 100:+.1f}%")
    print(f"         WMAPE meal (all centers) {wm:6.2f}% -> {'PASS' if wm <= 20 else 'NOT MET'} (<= 20%)")
    print(f"         prep factor {e['prep_factor']:.3f} (from validation)")
    print(f"         waste reduction vs MA {red:6.2f}% -> {'PASS' if red >= 20 and ok_s else 'NOT MET'} (>= 20%, shortage not above MA)")
    print(f"         shortage vs MA {e['shortage_change_vs_ma'] * 100:+.2f}% "
          f"({'not higher than MA' if ok_s else 'HIGHER than MA on test'})")
    print(f"         [raw forecast, no factor] waste reduction {e['waste_reduction_vs_ma_raw'] * 100:.1f}%, "
          f"shortage vs MA {e['shortage_change_vs_ma_raw'] * 100:+.1f}%")
"""),
        md("""
## 6) กราฟและข้อมูลที่ใช้ในรายงาน (CS461_final.docx)
กราฟในส่วนนี้คำนวณจาก `test` (ผลพยากรณ์รายแถวของชุดทดสอบ) และ `metrics` ของรอบนี้
ทุกกราฟบันทึกเป็น PNG และข้อมูลเป็น CSV ไว้ที่ `artifacts/report/` (รวมอยู่ใน artifacts.zip)
"""),
        code("""
import numpy as np
REP = 'artifacts/report'; os.makedirs(REP, exist_ok=True)
MODELS = ['ma', 'lstm', 'tft', 'ens']
names = {m: P.model_name(m, metrics) for m in MODELS}

def wm(a, p):
    return np.abs(a - p).sum() / np.abs(a).sum() * 100

def save(fig, name, table=None):
    fig.savefig(f'{REP}/{name}.png', dpi=150, bbox_inches='tight')
    if table is not None:
        table.to_csv(f'{REP}/{name}.csv')
    plt.show()

# ตารางที่ 3.1 / ภาพที่ 3.1 - เลือก k ของ MA บน validation
kc = res['k_curve'].sort_values('k').set_index('k')
fig, ax = plt.subplots(figsize=(7, 3.3))
ax.plot(kc.index, kc.WMAPE * 100, 'o-')
for k, r in kc.iterrows():
    ax.annotate(f'{r.WMAPE * 100:.1f}', (k, r.WMAPE * 100), textcoords='offset points', xytext=(0, 7), ha='center')
ax.set(xlabel='k (weeks averaged)', ylabel='validation WMAPE (%)', xticks=kc.index,
       title='Fig 3.1  MA window search on validation')
save(fig, 'fig3_1_ma_k', (kc * [100, 1, 1]).round(2).rename(columns={'WMAPE': 'WMAPE %'}))
(kc * [100, 1, 1]).round(2).rename(columns={'WMAPE': 'WMAPE %'})
"""),
        code("""
# ภาพที่ 3.2 - WMAPE บนชุดทดสอบของแต่ละรอบการทดลอง (รอบ 1-3 จากบันทึกการทดลองก่อนหน้า, รอบ 4 = รอบนี้)
cur = {m: metrics['models'][m]['test']['WMAPE'] * 100 for m in ['lstm', 'tft', 'ens']}
rounds = pd.DataFrame({'LSTM': [26.86, 26.83, 27.80, cur['lstm']],
                       'TFT': [27.46, 45.64, 26.81, cur['tft']],
                       'LSTM+TFT': [np.nan, np.nan, 26.80, cur['ens']]},
                      index=['round 1:\\nlog1p + MSE', 'round 2:\\nL1 + global min-max',
                             'round 3:\\nL1 + per-series scale', 'round 4 (final):\\n+ promo, bias, weighted ens.'])
ax = rounds.plot.bar(figsize=(10.5, 3.8), rot=0, width=0.75)
ax.axhline(metrics['models']['ma']['test']['WMAPE'] * 100, color='C0', ls='--', lw=1, label='MA baseline')
for c in ax.containers:
    ax.bar_label(c, labels=['' if np.isnan(v) or v == 0 else f'{v:.2f}' for v in c.datavalues], fontsize=7, padding=1)
ax.set(ylabel='test WMAPE (%)', ylim=(0, 50), title='Fig 3.2  Test WMAPE per experiment round'); ax.legend()
save(ax.figure, 'fig3_2_rounds', rounds.round(2))
rounds.round(2)
"""),
        code("""
# ภาพที่ 5.3 / ตารางที่ 5.5 - ผลการเตรียมตามค่าพยากรณ์
bus = pd.DataFrame({names[m]: {'waste % of demand': e[P.bk(e)]['waste_pct'] * 100,
                               'shortage % of demand': e[P.bk(e)]['shortage_pct'] * 100,
                               'stock-out rate % of rows': e[P.bk(e)]['stockout_rate'] * 100,
                               'waste (servings)': e[P.bk(e)]['waste_units'],
                               'shortage (servings)': e[P.bk(e)]['shortage_units']}
                    for m, e in metrics['models'].items()}).T
pct = bus.iloc[:, :3]
ax = pct.T.plot.bar(figsize=(9, 4), rot=0)
for c in ax.containers:
    ax.bar_label(c, fmt='%.1f', fontsize=8)
ax.set(ylabel='%', title='Fig 5.3  Over / under preparation and stock-out rate')
save(ax.figure, 'fig5_3_business', bus.round(2))
# ตารางที่ 5.6 - การลดของเตรียมเกินเทียบกับ MA
red = pd.DataFrame({names[m]: {'waste reduction vs MA %': e['waste_reduction_vs_ma'] * 100,
                               'shortage change vs MA %': e['shortage_change_vs_ma'] * 100}
                    for m, e in metrics['models'].items() if m != 'ma'}).T.round(2)
red.to_csv(f'{REP}/table5_6_waste_reduction.csv')
display(bus.round(2), red)
"""),
        code("""
# ภาพที่ 6.1 / ตารางที่ 6.2 - WMAPE ตามระดับการรวมยอด เทียบเป้าหมาย 20%
lv = P.levels_table(metrics)
ax = lv.plot.bar(figsize=(9, 4), rot=0)
ax.axhline(20, color='red', ls='--', lw=1.2, label='target 20%')
for c in ax.containers:
    ax.bar_label(c, fmt='%.1f', fontsize=7)
ax.set(ylabel='test WMAPE (%)', title='Fig 6.1  WMAPE by aggregation level'); ax.legend(ncol=5, fontsize=8)
save(ax.figure, 'fig6_1_levels', lv)
lv
"""),
        code("""
# ภาพที่ 6.2 - WMAPE แยกตามประเภทอาหาร
cat = pd.DataFrame({names[m]: pd.Series(e['wmape_by_category']) * 100
                    for m, e in metrics['models'].items()}).sort_values(names['tft'])
ax = cat.plot.barh(figsize=(8, 7))
ax.axvline(20, color='red', ls='--', label='target 20%'); ax.legend()
ax.set(xlabel='test WMAPE (%)', title='Fig 6.2  WMAPE by meal category')
save(ax.figure, 'fig6_2_category', cat.round(2))
cat.round(2)
"""),
        code("""
# ภาพที่ 6.3 / ตารางที่ 6.4 - WMAPE แยกตามขนาดอนุกรม (แบ่ง 4 กลุ่มตามยอดรวมในชุดทดสอบ)
vol = test.groupby(['center_id', 'meal_id']).actual.sum()
q = pd.qcut(vol, 4, labels=['Q1 small', 'Q2', 'Q3', 'Q4 large'])
tq = test.join(q.rename('size'), on=['center_id', 'meal_id'])
size = pd.DataFrame({names[m]: tq.groupby('size', observed=True).apply(
    lambda g: wm(g.actual, g[f'pred_{m}']), include_groups=False) for m in MODELS})
size['share of demand %'] = tq.groupby('size', observed=True).actual.sum() / tq.actual.sum() * 100
size['series'] = q.value_counts().reindex(size.index)
ax = size[[names[m] for m in MODELS]].plot.bar(figsize=(9, 4), rot=0)
ax.set_xticklabels([f'{i}\\n{s:.1f}% of demand' for i, s in size['share of demand %'].items()])
ax.set(ylabel='test WMAPE (%)', xlabel='series size (quartile of test volume)',
       title='Fig 6.3  WMAPE by series size')
save(ax.figure, 'fig6_3_size', size.round(2))
size.round(2)
"""),
        code("""
# ภาพที่ 6.4 - WMAPE รายสัปดาห์ในชุดทดสอบ (+ bias รายสัปดาห์)
wk = pd.DataFrame({names[m]: test.groupby('week').apply(lambda g: wm(g.actual, g[f'pred_{m}']),
                                                         include_groups=False) for m in MODELS})
bias = pd.DataFrame({names[m] + ' bias %': test.groupby('week').apply(
    lambda g: (g[f'pred_{m}'].sum() / g.actual.sum() - 1) * 100, include_groups=False) for m in MODELS})
ax = wk.plot(figsize=(9, 3.6), style='o-')
ax.set(xlabel='week', ylabel='WMAPE (%)', xticks=wk.index, title='Fig 6.4  Weekly test WMAPE')
save(ax.figure, 'fig6_4_weekly', wk.join(bias).round(2))
wk.join(bias).round(2)
"""),
        code("""
# ตารางที่ 6.5 - แถวที่ TFT พลาดมากที่สุด และอนุกรมที่ผิดพลาดรวมมากที่สุด
t2 = test.assign(abs_err_tft=(test.actual - test.pred_tft).abs())
worst_rows = t2.nlargest(8, 'abs_err_tft')[['week', 'center_id', 'meal_id', 'category', 'actual',
                                             'pred_ma', 'pred_lstm', 'pred_tft', 'pred_ens', 'abs_err_tft']].round(0)
worst_series = (t2.groupby(['center_id', 'meal_id', 'category'])
                  .agg(actual=('actual', 'sum'), abs_err_tft=('abs_err_tft', 'sum'))
                  .assign(wmape_tft=lambda d: d.abs_err_tft / d.actual * 100)
                  .nlargest(8, 'abs_err_tft').round(1))
worst_rows.to_csv(f'{REP}/table6_5_worst_rows.csv', index=False)
worst_series.to_csv(f'{REP}/worst_series.csv')
display(worst_rows, worst_series)
"""),
        md("## 7) ดาวน์โหลดผลลัพธ์\nดาวน์โหลด `artifacts.zip` จากแท็บ Output แล้วแตกไฟล์ไว้ที่ `cs461/artifacts/` ในเครื่อง"),
        code("import shutil\nshutil.make_archive('artifacts', 'zip', 'artifacts')\nprint(os.path.getsize('artifacts.zip') / 1e6, 'MB')"),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.validate(nb)
    nbf.write(nb, NB)
    print("wrote", NB)


if __name__ == "__main__":
    build()
