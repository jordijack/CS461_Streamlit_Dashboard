"""Write the full report into the group's CS461.docx (keeps its cover page and contribution table).

Run: .venv/Scripts/python scripts/build_report.py <in.docx> <out.docx>
Needs docs/diagrams/*.png, the notebook figures in artifacts/report/*.png and the CSVs in docs/report_figures/ (scripts/make_report_figures.py).
"""
import json
import re
import struct
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.recipes import prep_list, shopping_list  # noqa: E402

FIG = ROOT / "docs" / "report_figures"
DIA = ROOT / "docs" / "diagrams"
ART = ROOT / "artifacts"
NB = ART / "report"  # figures saved by cs461-finalproject.ipynb (section 4 and 6)
FONT = "TH SarabunPSK"
BODY, SMALL, H1, H2 = 32, 28, 40, 34  # half-points
TEXT_W = 9360  # dxa, Letter with 1" margins
M = json.loads((ART / "metrics.json").read_text(encoding="utf-8"))
MM = M["models"]


# ---------- XML helpers ----------
def run(text, bold=False, size=BODY, italic=False, highlight=None, color=None):
    text = re.sub(r"(?<![\w/.])-(?=\d)", "−", str(text))  # typographic minus for negative numbers
    rpr = f'<w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" w:eastAsia="{FONT}" w:cs="{FONT}"/>'
    if bold:
        rpr += "<w:b/><w:bCs/>"
    if italic:
        rpr += "<w:i/><w:iCs/>"
    if color:
        rpr += f'<w:color w:val="{color}"/>'
    rpr += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
    if highlight:
        rpr += f'<w:highlight w:val="{highlight}"/>'
    return f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


def runs(content, size=BODY, bold=False):
    """content: str, or list of str / (str, 'b') segments; **x** marks bold inside a str."""
    if isinstance(content, (str, tuple)):
        content = [content]
    out = []
    for seg in content:
        if isinstance(seg, tuple):
            out.append(run(seg[0], bold=True, size=size))
            continue
        for i, part in enumerate(re.split(r"\*\*", seg)):
            if part:
                out.append(run(part, bold=bold or i % 2 == 1, size=size))
    return "".join(out)


def para(content, jc="left", size=BODY, bold=False, before=0, after=80, ind_left=0, hanging=0,
         first=0, keep_next=False, page_break=False, outline=None, keep_lines=False):
    ppr = ""
    if keep_next:
        ppr += "<w:keepNext/>"
    if keep_lines:
        ppr += "<w:keepLines/>"
    if page_break:
        ppr += "<w:pageBreakBefore/>"
    ppr += f'<w:spacing w:before="{before}" w:after="{after}"/>'
    if ind_left or hanging or first:
        ind = f'<w:ind w:left="{ind_left}"'
        ind += f' w:hanging="{hanging}"' if hanging else ""
        ind += f' w:firstLine="{first}"' if first else ""
        ppr += ind + "/>"
    ppr += f'<w:jc w:val="{jc}"/>'
    if outline is not None:
        ppr += f'<w:outlineLvl w:val="{outline}"/>'
    return f"<w:p><w:pPr>{ppr}</w:pPr>{runs(content, size=size, bold=bold)}</w:p>"


def h1(text):
    return para(text, jc="center", size=H1, bold=True, after=240, keep_next=True, page_break=True, outline=0)


def h2(text):
    return para(text, jc="left", size=H2, bold=True, before=200, after=80, keep_next=True, outline=1)


def h3(text):
    return para(text, jc="left", bold=True, before=120, after=40, keep_next=True, outline=2)


def p(text, **kw):
    return para(text, first=kw.pop("first", 720), **kw)


def items(lst, numbered=True, ind=720):
    out = []
    for i, t in enumerate(lst, 1):
        mark = f"{i}. " if numbered else "• "
        seg = [mark] + (t if isinstance(t, list) else [t])
        out.append(para(seg, ind_left=ind, hanging=360))
    return "".join(out)


def caption(text):
    return para(text, jc="center", size=SMALL, bold=False, before=40, after=200)


def table_title(text):
    return para(text, jc="left", size=BODY, bold=True, before=160, after=60, keep_next=True)


def cell(content, w, header=False, jc="left", fill=None, keep=True):
    shade = "D9E2F3" if header else fill
    tcpr = f'<w:tcW w:w="{w}" w:type="dxa"/>'
    if shade:
        tcpr += f'<w:shd w:val="clear" w:color="auto" w:fill="{shade}"/>'
    paras = content if isinstance(content, list) and content and isinstance(content[0], list) else [content]
    body = "".join(
        f'<w:p><w:pPr>{"<w:keepNext/>" if keep else ""}<w:spacing w:before="20" w:after="20"/>'
        f'<w:jc w:val="{"center" if header else jc}"/></w:pPr>'
        f"{runs(c, size=SMALL, bold=header)}</w:p>" for c in paras)
    return f"<w:tc><w:tcPr>{tcpr}</w:tcPr>{body}</w:tc>"


def table(header, rows, widths, align=None, total=TEXT_W):
    widths = [round(w * total / sum(widths)) for w in widths]
    widths[-1] = total - sum(widths[:-1])
    align = align or ["left"] * len(widths)
    b = '<w:{0} w:val="single" w:sz="4" w:space="0" w:color="7F7F7F"/>'
    borders = "".join(b.format(x) for x in ["top", "left", "bottom", "right", "insideH", "insideV"])
    x = (f'<w:tbl><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/>'
         f'<w:tblBorders>{borders}</w:tblBorders><w:tblLayout w:type="fixed"/>'
         f'<w:tblCellMar><w:left w:w="90" w:type="dxa"/><w:right w:w="90" w:type="dxa"/></w:tblCellMar>'
         f'<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1" w:lastColumn="0" '
         f'w:noHBand="0" w:noVBand="1"/></w:tblPr><w:tblGrid>')
    x += "".join(f'<w:gridCol w:w="{w}"/>' for w in widths) + "</w:tblGrid>"
    x += ('<w:tr><w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>'
          + "".join(cell(h, w, header=True) for h, w in zip(header, widths)) + "</w:tr>")
    for i, r in enumerate(rows):
        fill = None
        if isinstance(r, dict):
            fill, r = r["fill"], r["cells"]
        x += ('<w:tr><w:trPr><w:cantSplit/></w:trPr>'
              + "".join(cell(c, w, jc=a, fill=fill, keep=i < len(rows) - 1) for c, w, a in zip(r, widths, align))
              + "</w:tr>")
    return x + "</w:tbl>" + para("", after=60)


IMAGES = []  # (rid, target name, source path)


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    return struct.unpack(">II", head[16:24])


def image(path, width_in=6.3, max_h_in=8.3):
    path = Path(path)
    rid = f"rIdRep{len(IMAGES) + 1}"
    name = f"report_{len(IMAGES) + 1}_{path.name}"
    IMAGES.append((rid, name, path))
    w, h = png_size(path)
    width_in = min(width_in, max_h_in * w / h)
    cx = int(width_in * 914400)
    cy = int(cx * h / w)
    pid = 2000 + len(IMAGES)
    a = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
    pic = 'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"'
    drawing = (
        f'<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:effectExtent l="0" t="0" r="0" b="0"/><wp:docPr id="{pid}" name="Picture {pid}"/>'
        f'<wp:cNvGraphicFramePr><a:graphicFrameLocks {a} noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        f'<a:graphic {a}><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f'<pic:pic {pic}><pic:nvPicPr><pic:cNvPr id="{pid}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
        f"</wp:inline></w:drawing>")
    return (f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="0"/><w:jc w:val="center"/></w:pPr>'
            f"<w:r>{drawing}</w:r></w:p>")


def pct(x, d=2):
    return f"{x * 100:.{d}f}%"


def num(x, d=0):
    return f"{x:,.{d}f}"


# ---------- numbers ----------
# Final results from the Kaggle run (artifacts/ from cs461-finalproject.ipynb).
total_actual = MM["ma"]["business"]["waste_units"] / MM["ma"]["business"]["waste_pct"]
ORDER = ["ma", "lstm", "tft", "ens"]
R3 = {k: (MM[k]["test"]["WMAPE"] * 100, MM[k]["test"]["MAE"], MM[k]["test"]["RMSE"], MM[k]["val"]["WMAPE"] * 100,
          MM[k]["bias_pct"] * 100) for k in ORDER}  # test WMAPE, MAE, RMSE, val WMAPE, bias (final run)
R3_BUS = {k: (MM[k]["business"]["waste_pct"] * 100, MM[k]["business"]["shortage_pct"] * 100,
              MM[k]["business"]["stockout_rate"] * 100) for k in ORDER}
R3_RED = {k: (MM[k]["waste_reduction_vs_ma"] * 100, MM[k]["shortage_change_vs_ma"] * 100) for k in ORDER[1:]}
R3_ING = {k: (MM[k]["ingredients"]["g"]["waste"], MM[k]["ingredients"]["ml"]["waste"]) for k in ORDER}
R3_LV = pd.DataFrame(M["wmape_levels"]).T[ORDER]
R3_LV.index = ["สาขา × เมนู", "เมนู (รวมทุกสาขา)", "ประเภทอาหาร × สาขา", "สาขา (รวมทุกเมนู)"]
TR = M["training"]
ENS_W = M["ens_weight"]


def f2(x):
    return f"{x:.2f}"


W = {k: R3[k][0] for k in ORDER}                       # test WMAPE %
LVM = {k: R3_LV.loc["เมนู (รวมทุกสาขา)", k] for k in ORDER}  # meal-level WMAPE %
NAMES = {"ma": "MA (k = 12)", "lstm": "LSTM", "tft": "TFT", "ens": "LSTM+TFT (ensemble)"}


def ing_red(k, i):
    return (1 - R3_ING[k][i] / R3_ING["ma"][i]) * 100


size = pd.read_csv(FIG / "size.csv", index_col=0)
worst = pd.read_csv(FIG / "worst_rows.csv")
t = pd.read_csv(ART / "test_predictions.csv")
meal_info = pd.read_csv(ART / "meal_info.csv")

# example Prep / Shopping list from the app (final TFT model in artifacts/), center 13, week 145
ex = t[(t.center_id == 13) & (t.week == 145)].copy()
ex["pred"] = ex.pred_tft
recipes = pd.read_csv(ART / "recipes.csv")
prep, _ = prep_list(ex[["meal_id", "pred"]], recipes)
shop = shopping_list(prep, 0)
ex_top = ex.nlargest(6, "pred").merge(meal_info, on="meal_id", suffixes=("", "_m"))
shop_top = shop.sort_values("qty", ascending=False).head(8)
n_meals_ex = len(ex)

# ---------- content ----------
B = []
A = B.append

# Abstract
A(para("บทคัดย่อ", jc="center", size=H1, bold=True, after=200, page_break=True, outline=0))
A(p("ร้านอาหารส่วนใหญ่กำหนดปริมาณวัตถุดิบที่จะเตรียมจากประสบการณ์และการคาดเดา จึงเกิดทั้งของเหลือทิ้งและของหมดก่อนเวลา "
    "โครงงานนี้พัฒนาระบบพยากรณ์ยอดสั่งรายเมนูของแต่ละสาขาล่วงหน้า 1 สัปดาห์แบบ rolling ด้วยโมเดล Deep Learning "
    "สองแบบ ได้แก่ LSTM และ Temporal Fusion Transformer (TFT) บนชุดข้อมูล Food Demand Forecasting จาก Kaggle "
    "(456,548 แถว, 3,597 อนุกรมเวลา, 145 สัปดาห์) แล้วแปลงผลพยากรณ์เป็น Prep List และ Shopping List ผ่านแอปต้นแบบ Streamlit "
    "โมเดลสุดท้ายเพิ่มตัวแปรบริบทโปรโมชัน ปรับ bias และถ่วงน้ำหนัก ensemble โดยเลือกค่าจากชุด Validation "
    f"บนชุดทดสอบ (สัปดาห์ 136–145) ensemble ของ LSTM และ TFT ได้ WMAPE {f2(W['ens'])}% TFT ได้ {f2(W['tft'])}% "
    f"และ LSTM ได้ {f2(W['lstm'])}% ดีกว่า Baseline แบบ Moving Average ({f2(W['ma'])}%) ราว 11 จุด "
    "แต่ยังไม่ถึงเป้าหมาย 20% ที่ระดับสาขา × เมนู ส่วนที่ระดับเมนูรวมทุกสาขา ซึ่งเป็นระดับที่ใช้สั่งวัตถุดิบ ทุกโมเดลผ่านเป้าหมาย "
    f"({f2(LVM['ens'])}–{f2(LVM['lstm'])}%) เมื่อจำลองการเตรียมวัตถุดิบตามผลพยากรณ์ ปริมาณที่เตรียมเกินลดลง "
    f"{R3_RED['tft'][0]:.1f}–{R3_RED['ens'][0]:.1f}% เทียบกับ Moving Average โดยของขาดของ TFT แทบเท่ากับ Moving Average "
    f"({R3_RED['tft'][1]:+.2f}%) และของ ensemble สูงกว่าเล็กน้อย ({R3_RED['ens'][1]:+.2f}%)",
    first=720))

# Chapter 1
A(h1("บทที่ 1 Introduction"))
A(h2("1.1 ภาพรวมโปรเจกต์"))
A(p("โครงงานนี้เสนอระบบทำนายความต้องการเมนูอาหารด้วยโมเดล Deep Learning เพื่อพยากรณ์ยอดสั่งของแต่ละเมนูในแต่ละสาขาล่วงหน้า "
    "1 สัปดาห์ แล้วแปลงผลพยากรณ์เป็นจำนวนจานที่ควรเตรียม (Prep List) และปริมาณวัตถุดิบที่ต้องสั่งซื้อ (Shopping List) "
    "ระบบประกอบด้วยสองส่วน ได้แก่ (1) โมเดล Moving Average, LSTM และ TFT ที่ฝึกบน GPU ของ Kaggle และ (2) แอปต้นแบบ Streamlit "
    "ที่ผู้ใช้เลือกวันที่ อัปโหลดยอดขาย และแก้ไขสูตรอาหารได้เอง เพื่อช่วยให้ร้านวางแผนการเตรียมวัตถุดิบได้แม่นยำขึ้นและลดขยะอาหาร"))
A(h2("1.2 ที่มาและความสำคัญ"))
A(p("ร้านอาหารส่วนใหญ่ยังกำหนดปริมาณการเตรียมวัตถุดิบจากประสบการณ์และการคาดเดาของผู้จัดการหรือเจ้าของร้าน "
    "ซึ่งไม่สะท้อนความต้องการของลูกค้าที่ผันผวนตามช่วงเวลา วันหยุดเทศกาล การทำโปรโมชัน หรือการปรับราคาขาย "
    "ทำให้เตรียมมากเกินไปหรือน้อยเกินไป ผลกระทบมีสี่ด้าน"))
A(items([
    "ต้นทุนและกำไร: วัตถุดิบสดที่เหลือทิ้งเป็นต้นทุนสูญเสียโดยตรง ส่วนสินค้าหมดทำให้เสียโอกาสทางรายได้ "
    "การพยากรณ์ช่วยลดการเตรียมเกิน ลดต้นทุนเน่าเสีย และเพิ่มกำไรสุทธิ",
    "การบริหารจัดการ: ลดภาระและความผิดพลาดของพ่อครัวและผู้จัดการจากการเดา เปลี่ยนเป็นวิธีที่มีมาตรฐานด้วยรายการวัตถุดิบที่ต้องเตรียม "
    "และช่วยให้ฝ่ายจัดซื้อสั่งวัตถุดิบจากซัพพลายเออร์ได้แม่นยำขึ้น",
    "ประสบการณ์ลูกค้า: ลดอัตราสินค้าหมด ลูกค้าได้รับอาหารตามต้องการสม่ำเสมอ",
    "สิ่งแวดล้อม: ลดปริมาณขยะอาหาร (Food Waste) ที่เกิดจากธุรกิจบริการอาหาร",
]))
A(h2("1.3 วัตถุประสงค์"))
A(items([
    "พัฒนาโมเดล Deep Learning (LSTM และ TFT) พยากรณ์ยอดสั่งของแต่ละเมนูล่วงหน้า 1 สัปดาห์ ให้ได้ WMAPE ไม่เกิน 20% บนชุดทดสอบ",
    "สร้างแอปต้นแบบด้วย Streamlit ให้ผู้ใช้เลือกวันที่ อัปโหลดข้อมูลยอดขาย และกรอกสูตรอาหาร แล้วแสดงผลพยากรณ์รายเมนู "
    "พร้อมรายการและปริมาณวัตถุดิบที่ควรเตรียม (Prep List / Shopping List)",
    "เปรียบเทียบ Baseline (Moving Average), LSTM และ TFT แล้วจำลองผลทางธุรกิจว่าการเตรียมวัตถุดิบตามผลพยากรณ์ลดของเหลือได้"
    "อย่างน้อย 20% เมื่อเทียบกับวิธีใช้ค่าเฉลี่ยย้อนหลัง",
]))

# Chapter 2
A(h1("บทที่ 2 Problem"))
A(h2("2.1 นิยามโจทย์ (Input / Output)"))
A(p("โจทย์เป็นการพยากรณ์อนุกรมเวลาหลายอนุกรม (multiple time series) แบบ regression โดยพยากรณ์ทีละ 1 สัปดาห์แบบ rolling "
    "คือเมื่อจะพยากรณ์สัปดาห์ t ระบบใช้ยอดจริงถึงสัปดาห์ t−1 เท่านั้น ส่วนราคาและโปรโมชันของสัปดาห์ t ถือว่ารู้ล่วงหน้า "
    "เพราะร้านเป็นผู้กำหนดเอง เมื่อได้ยอดจริงของสัปดาห์ t แล้วจึงพยากรณ์สัปดาห์ t+1 ต่อ ทีมเลือกวิธีนี้แทนการพยากรณ์ 10 สัปดาห์รวดเดียว "
    "เพราะร้านสั่งวัตถุดิบสดเป็นรอบสัปดาห์ และควรใช้ยอดขายล่าสุดทุกครั้งที่วางแผน"))
A(table_title("ตารางที่ 2.1 นิยาม Input และ Output"))
A(table(["รายการ", "รายละเอียด"], [
    ["หน่วยของการพยากรณ์", "1 อนุกรมเวลา = 1 สาขา × 1 เมนู (คีย์ center_id, meal_id) รวม 3,597 อนุกรม (77 สาขา × 51 เมนู)"],
    ["Input: ข้อมูลอดีต", "ยอดสั่ง num_orders ของ 26 สัปดาห์ล่าสุด (t−26 ถึง t−1) พร้อมตัวแปรราคาและโปรโมชันของสัปดาห์เหล่านั้น"],
    ["Input: ข้อมูลที่รู้ล่วงหน้า", "checkout_price, base_price, ส่วนลด (discount), emailer_for_promotion, homepage_featured, "
                                   "is_listed (เมนูวางขายหรือไม่), สัปดาห์ของปีในรูป sin/cos และตัวแปรบริบทโปรโมชัน price_change, rel_price, "
                                   "cat_promo_share ของสัปดาห์ t"],
    ["Input: ข้อมูลคงที่ (TFT)", "center_type, city_code, region_code, op_area ของสาขา และ category, cuisine ของเมนู"],
    ["Output", "ยอดสั่ง (จาน) ของสัปดาห์ t ของทุกอนุกรม"],
    ["การนำไปใช้", "จำนวนจานที่เตรียม = ceil(prep factor × ค่าพยากรณ์) แล้วคูณสูตรอาหารเป็น Prep List และ Shopping List"],
], [2.2, 7]))
A(h2("2.2 ข้อมูลที่ใช้"))
A(items([
    "แหล่งที่มา: Kaggle, Food Demand Forecasting (https://www.kaggle.com/datasets/kannanaikkal/food-demand-forecasting) "
    "ประกอบด้วย train.csv, test.csv, meal_info.csv, fulfilment_center_info.csv และ sample_submission.csv",
    "ขนาด: train.csv มี 456,548 แถว 9 คอลัมน์ ครอบคลุมสัปดาห์ที่ 1–145 จาก 77 สาขาและ 51 เมนู รวม 3,597 อนุกรม",
    "คอลัมน์: id, week, center_id, meal_id, checkout_price, base_price, emailer_for_promotion, homepage_featured, "
    "num_orders (ตัวแปรเป้าหมาย)",
    f"meal_info.csv บอกประเภทอาหาร ({meal_info.category.nunique()} ประเภท) และสัญชาติอาหาร ({meal_info.cuisine.nunique()} แบบ) "
    "ส่วน fulfilment_center_info.csv บอกเมือง ภูมิภาค ประเภท และขนาดพื้นที่ของสาขา",
    "test.csv ของ Kaggle ไม่มียอดจริง (num_orders) จึงใช้เฉพาะ train.csv และตัดช่วงท้ายเป็นชุดทดสอบ",
    f"ชุดทดสอบมี {M['n_test_rows']:,} แถว ยอดจริงรวม {num(total_actual)} จาน",
]))
A(h2("2.3 การแบ่ง Train / Validation / Test"))
A(p("แบ่งตามลำดับเวลาเพื่อไม่ให้ข้อมูลอนาคตรั่วเข้าสู่การฝึก ตัวปรับสเกลทุกตัวคำนวณจากสัปดาห์ ≤ 125 เท่านั้น"))
A(table_title("ตารางที่ 2.2 การแบ่งชุดข้อมูล"))
A(table(["ชุดข้อมูล", "ช่วงสัปดาห์", "จำนวนสัปดาห์", "ใช้ทำอะไร"], [
    ["Train", "1 – 125", "125", "ฝึกน้ำหนักของโมเดล และคำนวณตัวปรับสเกล"],
    ["Validation", "126 – 135", "10", "Early stopping, เลือก k ของ Moving Average, เลือก prep factor"],
    ["Test", "136 – 145", "10", f"ประเมินผลครั้งสุดท้ายเท่านั้น ({M['n_test_rows']:,} แถว)"],
], [1.4, 1.5, 1.4, 5], align=["left", "center", "center", "left"]))

# Chapter 3
A(h1("บทที่ 3 Solution & Method"))
A(h2("3.1 แนวทางแก้ปัญหาและเหตุผล"))
A(p("ใช้แนวทาง global model คือฝึกโมเดลเดียวกับทุกอนุกรมพร้อมกัน แทนการฝึกโมเดลแยก 3,597 ตัว "
    "เพราะเมนูและสาขาจำนวนมากมีรูปแบบคล้ายกัน (เช่น ยอดพุ่งเมื่อมีโปรโมชันหรือลดราคา) อนุกรมที่มีข้อมูลน้อยจึงได้เรียนรู้จากอนุกรมอื่น "
    "และดูแลรักษาโมเดลง่ายกว่า ขั้นตอนหลักมีดังนี้"))
A(items([
    "**Baseline — Moving Average (MA):** ค่าเฉลี่ยยอดสั่ง k สัปดาห์ล่าสุด ไม่รู้ราคาหรือโปรโมชัน จึงเป็นตัวแทนวิธี "
    "\"เฉลี่ยย้อนหลัง\" ที่ร้านใช้อยู่ และเป็นจุดเทียบของโมเดล Deep Learning",
    "**LSTM:** เรียนรู้ลำดับยอดสั่ง 26 สัปดาห์ย้อนหลังพร้อมราคาและโปรโมชัน (darts RNNModel)",
    "**TFT:** ใช้ข้อมูลครบสามแบบ คือข้อมูลคงที่ของสาขาและเมนู ข้อมูลอดีต และข้อมูลที่รู้ล่วงหน้า พร้อมกลไก attention (darts TFTModel)",
    f"**LSTM+TFT ensemble:** ค่าเฉลี่ยถ่วงน้ำหนักของสองโมเดล ({ENS_W:.1f} × LSTM + {1 - ENS_W:.1f} × TFT) "
    "โดยเลือกน้ำหนักที่ให้ WMAPE ต่ำสุดบนชุด Validation เพื่อลดความแปรปรวนของแต่ละโมเดล",
    f"**ปรับ bias:** คูณค่าพยากรณ์ของแต่ละโมเดลด้วยตัวคูณ 0.85–1.15 ที่ให้ WMAPE ต่ำสุดบนชุด Validation "
    f"(LSTM {TR['lstm']['bias_factor']:.2f}, TFT {TR['tft']['bias_factor']:.2f}) แก้การทายต่ำกว่าจริงอย่างเป็นระบบ",
    "อนุกรมที่โมเดลไม่เคยเห็นตอนฝึก (เช่น สาขาหรือเมนูใหม่) ใช้ค่า MA แทน",
    "แปลงผลพยากรณ์เป็นจำนวนจานและวัตถุดิบ แล้วจำลองผลทางธุรกิจ (เตรียมเกิน เตรียมขาด และอัตราของหมด) โดยเลือกตัวคูณการเตรียม "
    "(prep factor) จากชุด Validation",
    "เครื่องมือ: Python, darts 0.48 บน PyTorch / PyTorch Lightning ฝึกบน GPU ของ Kaggle และแอป Streamlit รันบนเครื่องผู้ใช้",
]))
A(h2("3.2 การเตรียมข้อมูล"))
A(items([
    "สร้างตารางรายสัปดาห์ให้ครบทุกอนุกรม: สัปดาห์ที่ไม่มีแถวในข้อมูลแปลว่าเมนูไม่ได้วางขาย จึงให้ num_orders = 0 และ is_listed = 0",
    "เติมราคาที่หายด้วยราคาก่อนหน้า/ถัดไปของอนุกรมเดียวกัน (forward/backward fill) และให้ธงโปรโมชันที่หายเป็น 0",
    "สร้างตัวแปรใหม่: discount = 1 − checkout_price / base_price และสัปดาห์ของปีในรูป sin/cos (คาบ 52 สัปดาห์) เพื่อจับฤดูกาล",
    "ตัวแปรบริบทโปรโมชัน: price_change = ราคาเทียบสัปดาห์ก่อนของอนุกรมเดียวกัน, rel_price = ราคาเทียบราคาเฉลี่ย"
    "ของเมนูเดียวกันทุกสาขาในสัปดาห์นั้น และ cat_promo_share = สัดส่วนเมนูอื่นในหมวดเดียวกันของสาขาที่จัดโปรโมชัน "
    "(เมนูข้างเคียงที่จัดโปรอาจดึงยอดไป) ทั้งหมดเป็นข้อมูลที่ร้านรู้ล่วงหน้า",
    "รวมข้อมูลเมนูและสาขาจาก meal_info.csv และ fulfilment_center_info.csv เป็นข้อมูลคงที่ (static covariates) ของแต่ละอนุกรม "
    "แล้วเข้ารหัสค่าประเภทเป็นลำดับเลข (ordinal) เพื่อใช้กับ embedding ของ TFT",
    "เติมช่วงต้นของอนุกรมที่เริ่มขายทีหลัง (left-pad) ด้วยยอด 0 และ is_listed = 0 ให้ทุกอนุกรมเริ่มสัปดาห์เดียวกัน",
    "ปรับสเกลยอดสั่งแยกรายอนุกรม: หารด้วยค่าเฉลี่ยยอดสั่งของอนุกรมนั้นในสัปดาห์ที่วางขายของชุด Train (ขั้นต่ำ 1) "
    "ทำให้สาขาเล็กและใหญ่อยู่ในช่วงค่าใกล้กัน ส่วนตัวแปรร่วมใช้ Min-Max ที่คำนวณจากชุด Train เท่านั้น "
    "หลังพยากรณ์คูณกลับเป็นจำนวนจานและตัดค่าติดลบเป็น 0",
    "การพยากรณ์แบบ rolling: สัปดาห์ t ของชุด Validation/Test ใช้ยอดจริงถึง t−1 เท่านั้น ป้องกันข้อมูลอนาคตรั่ว",
]))
A(h2("3.3 Baseline: Moving Average"))
A(p("เฉลี่ยยอดสั่งของ k สัปดาห์ล่าสุดที่เมนูวางขายของแต่ละอนุกรม แล้วใช้เป็นค่าพยากรณ์ของสัปดาห์ถัดไป (rolling ทีละสัปดาห์เหมือนโมเดลอื่น) "
    "หากอนุกรมไม่มีข้อมูลในหน้าต่าง ใช้ค่าเฉลี่ยของเมนูนั้น และหากยังไม่มี ใช้ค่าเฉลี่ยรวม "
    "ทดลอง k ∈ {1, 2, 3, 4, 6, 8, 12} บนชุด Validation แล้วเลือก k ที่ WMAPE ต่ำที่สุด"))
kc = sorted(M["ma_k_curve"], key=lambda r: r["WMAPE"])
A(table_title("ตารางที่ 3.1 ผลการเลือก k บนชุด Validation (สัปดาห์ 126–135)"))
A(table(["k (สัปดาห์)", "WMAPE", "MAE (จาน)", "RMSE (จาน)"],
        [{"fill": "E2EFDA", "cells": [str(r["k"]), pct(r["WMAPE"]), num(r["MAE"], 2), num(r["RMSE"], 2)]}
         if r["k"] == M["ma_k"] else [str(r["k"]), pct(r["WMAPE"]), num(r["MAE"], 2), num(r["RMSE"], 2)] for r in kc],
        [1, 1, 1, 1], align=["center"] * 4))
A(image(NB / "fig3_1_ma_k.png", 5.6))
A(caption("ภาพที่ 3.1 WMAPE บนชุด Validation ของ Moving Average ตามจำนวนสัปดาห์ที่นำมาเฉลี่ย"))
A(p("k = 12 พลาดน้อยที่สุด เพราะการเฉลี่ยย้อนหลังนานขึ้นช่วยลดผลของสัปดาห์ที่ยอดพุ่งหรือตกผิดปกติ จึงใช้ MA(k = 12) เป็น Baseline"))
A(h2("3.4 การฝึกโมเดล LSTM และ TFT"))
A(table_title("ตารางที่ 3.2 Hyperparameter และการฝึก (โมเดลสุดท้าย)"))
A(table(["รายการ", "LSTM", "TFT"], [
    ["คลาสใน darts", "RNNModel (model = \"LSTM\")", "TFTModel"],
    ["ความยาว input / output", "26 สัปดาห์ / 1 สัปดาห์", "26 สัปดาห์ / 1 สัปดาห์"],
    ["ขนาดโมเดล", "LSTM 2 ชั้น, hidden 64", "hidden 32, LSTM encoder/decoder 1 ชั้น, attention 4 heads, "
                                          "categorical embedding ของข้อมูลคงที่"],
    ["Dropout", "0.1", "0.1"],
    ["Optimizer", "Adam, learning rate 0.001", "Adam, learning rate 0.001"],
    ["Loss", "L1 (MAE) บนยอดสั่งที่ปรับสเกลรายอนุกรม ถ่วงน้ำหนักด้วยค่าเฉลี่ยของอนุกรม",
     "L1 (MAE) บนยอดสั่งที่ปรับสเกลรายอนุกรม ถ่วงน้ำหนักด้วยค่าเฉลี่ยของอนุกรม"],
    ["ข้อมูลเข้าต่อสัปดาห์", "ยอดสั่ง + 11 ตัวแปร", "ยอดสั่ง + 11 ตัวแปร และข้อมูลคงที่ 6 ตัว"],
    ["Batch size", "2,048", "2,048"],
    ["ตัวอย่างต่ออนุกรม", "สุ่มสูงสุด 52 หน้าต่างต่ออนุกรมต่อ epoch", "สุ่มสูงสุด 52 หน้าต่างต่ออนุกรมต่อ epoch"],
    ["จำนวน Epoch", "สูงสุด 60, early stopping ดู val_loss (patience 5)", "สูงสุด 60, early stopping ดู val_loss (patience 5)"],
    ["Epoch ที่ฝึกจริง", f"{TR['lstm']['epochs']} (ดีที่สุด epoch {TR['lstm']['best_epoch']})",
     f"{TR['tft']['epochs']} (ดีที่สุด epoch {TR['tft']['best_epoch']})"],
    ["ตัวคูณ bias (จาก Validation)", f"{TR['lstm']['bias_factor']:.2f}", f"{TR['tft']['bias_factor']:.2f}"],
    ["เวลาฝึก / ฝึก + พยากรณ์", f"{num(TR['lstm']['seconds_fit'])} / {num(TR['lstm']['seconds_total'])} วินาที",
     f"{num(TR['tft']['seconds_fit'])} / {num(TR['tft']['seconds_total'])} วินาที"],
    ["Seed / ฮาร์ดแวร์", "42 / GPU ของ Kaggle (PyTorch 2.11, CUDA)", "42 / GPU ของ Kaggle (PyTorch 2.11, CUDA)"],
], [2, 3.5, 3.5]))
A(p("การถ่วงน้ำหนัก L1 loss ด้วยค่าเฉลี่ยของอนุกรมทำให้ loss เท่ากับ L1 บนยอดสั่งจริง ซึ่งสอดคล้องกับ WMAPE ที่ใช้วัดผล "
    "เลือก Adam เพราะปรับ learning rate รายพารามิเตอร์และเป็นค่ามาตรฐานที่ทำงานได้ดีกับ LSTM และ Transformer "
    "ส่วน early stopping บนชุด Validation ใช้ป้องกัน overfitting และเก็บน้ำหนักที่ดีที่สุดไว้ใช้พยากรณ์"))

# Chapter 4
A(h1("บทที่ 4 Model Architecture"))
A(h2("4.1 โครงสร้างโมเดลและไดอะแกรม"))
A(p("**LSTM** รับลำดับ 26 สัปดาห์ โดยแต่ละสัปดาห์มีข้อมูล 12 ค่า (ยอดสั่งที่ปรับสเกลแล้ว 1 ค่า และตัวแปรราคา/โปรโมชัน/ฤดูกาล 11 ค่า) "
    "ผ่าน LSTM 2 ชั้น ชั้นละ 64 หน่วย แล้วใช้ hidden state ของสัปดาห์สุดท้ายผ่าน Linear 64 → 1 เป็นยอดสั่งของสัปดาห์ t (ภาพที่ 4.1)"))
A(image(DIA / "lstm_architecture.png", 6.3))
A(caption("ภาพที่ 4.1 สถาปัตยกรรม LSTM"))
A(p("**TFT** แยกข้อมูลเข้าเป็นสามกลุ่ม คือข้อมูลคงที่ (ผ่าน categorical embedding) ข้อมูลอดีต 26 สัปดาห์ และข้อมูลที่รู้ล่วงหน้าของสัปดาห์ t "
    "แต่ละกลุ่มผ่าน Variable Selection Network เพื่อให้น้ำหนักตัวแปร จากนั้น LSTM encoder–decoder จับรูปแบบช่วงใกล้ "
    "Static Enrichment ผสมข้อมูลสาขา/เมนูเข้ากับลำดับเวลา และ Multi-Head Attention ดูย้อนหลังทั้ง 26 สัปดาห์ "
    "ทุกขั้นมี gate และ residual connection ก่อนออกผ่าน Linear 32 → 1 (ภาพที่ 4.2)"))
A(image(DIA / "tft_architecture.png", 6.1, max_h_in=7.2))
A(caption("ภาพที่ 4.2 สถาปัตยกรรม TFT (ตัวเลขในกล่อง = จำนวนพารามิเตอร์ของแต่ละส่วน)"))
A(h2("4.2 หน้าที่ของแต่ละส่วน"))
A(table_title("ตารางที่ 4.1 หน้าที่ของแต่ละส่วนใน LSTM"))
A(table(["ส่วน", "หน้าที่"], [
    ["ข้อมูลเข้า (26 × 12)", "ยอดสั่งย้อนหลังและตัวแปรร่วมของแต่ละสัปดาห์ ตัวแปรร่วมของสัปดาห์ t ป้อนพร้อมกันเพื่อให้รู้ราคา/โปรโมชันล่วงหน้า"],
    ["LSTM ชั้นที่ 1", "อ่านลำดับทีละสัปดาห์ ใช้ input/forget/output gate และ cell state จำแนวโน้ม ระดับยอด และผลของโปรโมชัน"],
    ["Dropout 0.1", "สุ่มปิดบางหน่วยระหว่างชั้นตอนฝึก ลด overfitting"],
    ["LSTM ชั้นที่ 2", "สร้างตัวแทนที่ซับซ้อนขึ้นจากผลของชั้นที่ 1"],
    ["Linear 64 → 1", "แปลง hidden state ของสัปดาห์สุดท้ายเป็นยอดสั่ง (สเกลที่ปรับแล้ว) แล้วแปลงกลับเป็นจำนวนจาน"],
], [2.3, 7]))
A(table_title("ตารางที่ 4.2 หน้าที่ของแต่ละส่วนใน TFT"))
A(table(["ส่วน", "หน้าที่"], [
    ["Categorical embeddings", "แปลงค่าประเภท เช่น เมือง (51 ค่า → 16 มิติ) และประเภทอาหาร (14 ค่า → 8 มิติ) เป็นเวกเตอร์ที่เรียนรู้ได้"],
    ["Static covariate encoders (GRN × 4)", "สร้าง context จากข้อมูลคงที่ 4 ชุด ใช้ช่วยเลือกตัวแปร เป็นค่าเริ่มต้นของ LSTM และใช้ใน static enrichment"],
    ["Variable Selection Networks", "ให้น้ำหนักว่าตัวแปรใดสำคัญในแต่ละสัปดาห์ เช่น ส่วนลดหรือ homepage_featured และตัดสัญญาณรบกวน"],
    ["LSTM encoder–decoder", "encoder อ่านอดีต 26 สัปดาห์ decoder ต่อไปยังสัปดาห์ t ด้วยข้อมูลที่รู้ล่วงหน้า จับรูปแบบช่วงใกล้"],
    ["Gate + Add & Norm (GLU)", "ควบคุมว่าจะใช้ผลของแต่ละชั้นมากน้อยเพียงใด พร้อม residual connection ให้ฝึกได้เสถียร"],
    ["Static enrichment (GRN)", "ผสมลักษณะของสาขาและเมนูเข้ากับลำดับเวลา ให้โมเดลแยกพฤติกรรมของแต่ละอนุกรมได้"],
    ["Interpretable Multi-Head Attention", "ดูความสัมพันธ์ระยะไกลในอดีต เช่น สัปดาห์ที่เคยมีโปรโมชันคล้ายกัน และแสดงน้ำหนักให้อธิบายผลได้"],
    ["Position-wise feed-forward (GRN)", "แปลงผลหลัง attention แบบไม่เชิงเส้นก่อนออกผล"],
    ["Linear 32 → 1", "ให้ค่าพยากรณ์ยอดสั่งของสัปดาห์ t"],
], [2.8, 6.5]))
A(h2("4.3 จำนวนพารามิเตอร์"))
A(table_title("ตารางที่ 4.3 จำนวนพารามิเตอร์ของ LSTM"))
A(table(["ส่วน", "วิธีคำนวณ", "จำนวนพารามิเตอร์"], [
    ["LSTM ชั้นที่ 1", "4 × (64 × (12 + 64) + 2 × 64)", "19,968"],
    ["LSTM ชั้นที่ 2", "4 × (64 × (64 + 64) + 2 × 64)", "33,280"],
    ["Linear 64 → 1", "64 + 1", "65"],
    [("รวม (ตรงกับจำนวนใน state_dict ของโมเดลที่ฝึก)", "b"), "", ("53,313", "b")],
], [3.5, 3.5, 1.8], align=["left", "left", "right"]))
A(table_title("ตารางที่ 4.4 จำนวนพารามิเตอร์ของ TFT"))
A(table(["ส่วน", "จำนวนพารามิเตอร์"], [
    ["Categorical embeddings", "989"],
    ["Static variable selection", "1,796"],
    ["Encoder variable selection", "12,828"],
    ["Decoder variable selection", "11,638"],
    ["Static covariate encoders (GRN × 4)", "17,152"],
    ["LSTM encoder", "8,448"],
    ["LSTM decoder", "8,448"],
    ["Gate + Add & Norm × 3", "6,528"],
    ["Static enrichment (GRN)", "5,312"],
    ["Interpretable multi-head attention", "2,632"],
    ["Position-wise feed-forward (GRN)", "4,288"],
    ["Linear 32 → 1", "33"],
    [("รวม (นับจาก state_dict)", "b"), ("80,092", "b")],
    ["พารามิเตอร์ที่ฝึกได้", "79,964"],
], [5.2, 2.4], align=["left", "right"]))
A(p("ข้อมูลคงที่ของสาขาและเมนูเข้ารหัสด้วย embedding ขนาดเล็ก Static variable selection จึงมีพารามิเตอร์เพียง 1,796 ค่า "
    "ส่วนที่ใหญ่ที่สุดคือ Static covariate encoders และ Encoder/Decoder variable selection ซึ่งเลือกน้ำหนักของตัวแปรรายสัปดาห์ "
    "ผลต่าง 128 ค่าระหว่างผลรวมใน state_dict กับพารามิเตอร์ที่ฝึกได้เป็น buffer ที่ไม่ได้ฝึก"))
A(h2("4.4 เหตุผลที่เลือกสถาปัตยกรรมนี้"))
A(items([
    "**LSTM** เป็นโมเดลลำดับมาตรฐานที่จำรูปแบบช่วงเวลาได้ผ่าน cell state และ gate แก้ปัญหา vanishing gradient ของ RNN ธรรมดา "
    f"มีพารามิเตอร์น้อย (53,313) ฝึกเร็ว ({num(TR['lstm']['seconds_fit'])} วินาที เทียบกับ TFT "
    f"{num(TR['tft']['seconds_fit'])} วินาที) จึงเหมาะเป็นโมเดล Deep Learning ตัวแรกที่เทียบกับ Baseline",
    "**TFT** ออกแบบมาสำหรับการพยากรณ์ที่มีตัวแปรสามแบบตรงกับโจทย์นี้ คือข้อมูลคงที่ของสาขา/เมนู ข้อมูลอดีต "
    "และข้อมูลที่รู้ล่วงหน้า (ราคาและโปรโมชันที่ร้านกำหนดเอง) และอธิบายได้ว่าตัวแปรใดสำคัญผ่าน variable selection และ attention",
    "ทั้งสองเป็น global model ใช้โมเดลเดียวกับ 3,597 อนุกรม และรับตัวแปรร่วมของสัปดาห์ที่พยากรณ์ได้ ซึ่ง MA ทำไม่ได้",
    "ใช้ทั้งสองแบบเพื่อเปรียบเทียบว่าโครงสร้างที่ซับซ้อนกว่า (TFT) คุ้มค่ากับโจทย์นี้หรือไม่ และนำมาเฉลี่ยถ่วงน้ำหนักเป็น ensemble ได้",
]))

# Chapter 5
A(h1("บทที่ 5 Result"))
A(h2("5.1 ผลการพยากรณ์บนชุดทดสอบ (สัปดาห์ 136–145)"))
A(p("ผลในบทนี้มาจากการรันโมเดลสุดท้ายบน Kaggle พยากรณ์ล่วงหน้า 1 สัปดาห์แบบ rolling ทุก 3,597 อนุกรม "
    "วัดที่ระดับสาขา × เมนู (ระดับละเอียดที่สุด) ค่า bias = ยอดพยากรณ์รวม / ยอดจริงรวม − 1"))
A(table_title("ตารางที่ 5.1 ตัวชี้วัดความแม่นยำ"))
A(table(["โมเดล", "WMAPE (Val)", "WMAPE (Test)", "MAE (จาน)", "RMSE (จาน)", "Bias"],
        [[NAMES[k], f"{v[3]:.2f}%", f"{v[0]:.2f}%", f"{v[1]:.2f}", f"{v[2]:.2f}", f"{v[4]:+.2f}%"] for k, v in R3.items()],
        [2.4, 1.3, 1.3, 1.2, 1.2, 1.1], align=["left"] + ["center"] * 5))
A(p(f"ensemble ได้ผลดีที่สุด (WMAPE {f2(W['ens'])}%) รองลงมาคือ TFT ({f2(W['tft'])}%) ลด WMAPE จาก MA ราว "
    f"{W['ma'] - W['ens']:.1f} จุด ลด MAE ลง {(1 - R3['ens'][1] / R3['ma'][1]) * 100:.0f}% "
    f"และลด RMSE ลง {(1 - R3['ens'][2] / R3['ma'][2]) * 100:.0f}% TFT มี bias ใกล้ 0 ที่สุด ({R3['tft'][4]:+.2f}%) "
    f"ส่วน LSTM ได้ {f2(W['lstm'])}% และ MA พยากรณ์สูงเกินจริง {R3['ma'][4]:.0f}%"))
A(image(NB / "fig5_1_weekly_total.png", 6.3))
A(caption("ภาพที่ 5.1 ยอดสั่งรวมทุกอนุกรมรายสัปดาห์ เทียบยอดจริงกับค่าพยากรณ์ของแต่ละโมเดล"))
A(image(NB / "fig5_2_top_series.png", 6.3))
A(caption("ภาพที่ 5.2 ตัวอย่างผลพยากรณ์ของ 4 อนุกรมที่มียอดสั่งสูงที่สุดในชุดทดสอบ"))
A(h2("5.2 กราฟ loss และ accuracy ระหว่างการฝึก"))
A(p("บันทึก loss ของชุด Train และ Validation ทุก epoch ด้วย callback ของ PyTorch Lightning โจทย์นี้เป็น regression "
    "จึงไม่มี accuracy แบบ classification ใช้ accuracy = 100 − WMAPE แทน โดย WMAPE ราย epoch ประมาณจาก loss "
    "(loss ÷ ค่าเฉลี่ยยอดสั่งที่ถ่วงน้ำหนักแบบเดียวกัน) เส้นประแนวตั้งคือ epoch ที่ validation loss ต่ำสุด ซึ่งเป็นน้ำหนักที่ใช้จริง"))
A(image(NB / "fig_learning_curves.png", 6.3))
A(caption("ภาพที่ 5.3 loss และ accuracy (100 − WMAPE) ของชุด Train และ Validation ในแต่ละ epoch"))
HL = {k: pd.read_csv(ART / k / "history.csv") for k in ["lstm", "tft"]}
A(table_title("ตารางที่ 5.2 สรุปการฝึก"))
A(table(["โมเดล", "Epoch ที่ฝึก / ดีที่สุด", "Val loss ต่ำสุด", "Val accuracy ที่ epoch ดีที่สุด", "พารามิเตอร์", "เวลาฝึก"], [
    [NAMES[k], f"{TR[k]['epochs']} / {TR[k]['best_epoch']}", f"{TR[k]['best_val_loss']:.4f}",
     f"{HL[k].val_accuracy.iloc[TR[k]['best_epoch'] - 1]:.1f}%", n, f"{num(TR[k]['seconds_fit'])} วินาที"]
    for k, n in [("lstm", "53,313"), ("tft", "79,964")]],
    [1.2, 1.9, 1.5, 2.2, 1.4, 1.4], align=["left"] + ["center"] * 5))
A(p(f"LSTM ลู่เข้าเร็วใน 3 epoch แรกและ validation loss ยังลดช้า ๆ จนหยุดที่ epoch {TR['lstm']['epochs']} "
    f"ส่วน TFT validation loss นิ่งหลัง epoch 10 ขณะที่ train loss ยังลดต่อ (เริ่ม overfit) early stopping จึงเก็บน้ำหนักของ epoch "
    f"{TR['tft']['best_epoch']} ไว้ ทั้งสองโมเดลได้ validation accuracy ราว 73–74% สอดคล้องกับ WMAPE จริงบน Validation "
    f"({R3['lstm'][3]:.2f}% และ {R3['tft'][3]:.2f}%)"))
A(h2("5.3 ตัวอย่างผลลัพธ์จากแดชบอร์ด: Prep List และ Shopping List"))
A(p("ภาพในหัวข้อนี้จับจากแอป Streamlit ที่ใช้งานจริง (app/app.py) ใช้ข้อมูลตัวอย่าง 40 สัปดาห์ล่าสุด "
    "ตั้งค่าเป็นสัปดาห์ 145 (สัปดาห์สุดท้ายที่มียอดจริงให้เทียบ) โมเดล TFT และเลือกเฉพาะสาขา 13 "
    "แอปแปลงเลขสัปดาห์เป็นวันที่จากวันที่เริ่มของสัปดาห์ที่ 1 ที่ผู้ใช้กำหนด"))
A(image(NB / "dash_full.png", 6.3))
A(caption("ภาพที่ 5.4 หน้าแดชบอร์ด แท็บพยากรณ์รายเมนู: แถบตั้งค่าด้านซ้าย ยอดพยากรณ์รวม จำนวนสาขา × เมนู "
          "WMAPE ของสัปดาห์ และตารางค่าพยากรณ์เทียบยอดจริงรายเมนู"))
A(p("แท็บ Prep List คูณยอดพยากรณ์ของแต่ละเมนูด้วยปริมาณต่อจานในสูตรอาหาร ได้ปริมาณวัตถุดิบที่ต้องเตรียมแยกตามเมนู "
    "ส่วนแท็บ Shopping List รวมวัตถุดิบชนิดเดียวกันจากทุกเมนูเป็นรายการซื้อ และเผื่อเพิ่มได้ด้วย safety buffer "
    "ทั้งสองแท็บดาวน์โหลดเป็น CSV ได้ สูตรอาหารชุดเริ่มต้นเป็นข้อมูลสมมติ สร้างจากประเภทอาหาร "
    "เพราะชุดข้อมูลไม่มีสูตรจริง ผู้ใช้แก้ไขหรืออัปโหลดสูตรจริงได้ในแท็บสูตรอาหาร"))
A(image(NB / "dash_prep.png", 5.8))
A(caption("ภาพที่ 5.5 แท็บ Prep List: จำนวนจานและปริมาณวัตถุดิบที่ต้องเตรียมของแต่ละเมนู"))
A(image(NB / "dash_shop.png", 5.8))
A(caption("ภาพที่ 5.6 แท็บ Shopping List: ปริมาณวัตถุดิบรวมทุกเมนูของสาขาที่เลือก"))
A(h2("5.4 ผลการจำลองทางธุรกิจ"))
A(p(f"จำลองการเตรียม ceil(prep factor × ค่าพยากรณ์) จานต่ออนุกรมต่อสัปดาห์ เทียบกับยอดจริงรวม {num(total_actual)} จาน "
    "prep factor เลือกจากชุด Validation เป็นค่าน้อยที่สุดที่ทำให้ของขาดไม่มากกว่า MA ซึ่งทุกโมเดลได้ 1.000 "
    "(บน Validation ไม่ต้องเผื่อเพิ่ม) waste = ส่วนที่เตรียมเกิน, shortage = ส่วนที่เตรียมขาด, "
    "stock-out rate = สัดส่วนแถวที่เตรียมไม่พอ"))
A(table_title("ตารางที่ 5.3 ผลการเตรียมตามค่าพยากรณ์"))
A(table(["โมเดล", "เตรียมเกิน (% ยอดจริง)", "เตรียมขาด (% ยอดจริง)", "Stock-out rate"],
        [[NAMES[k], f"{v[0]:.2f}%", f"{v[1]:.2f}%", f"{v[2]:.2f}%"] for k, v in R3_BUS.items()],
        [2.6, 2.2, 2.2, 1.8], align=["left"] + ["center"] * 3))
A(image(NB / "fig5_3_business.png", 6.0))
A(caption("ภาพที่ 5.7 สัดส่วนการเตรียมเกิน เตรียมขาด และอัตราของหมดของแต่ละโมเดล"))
A(table_title("ตารางที่ 5.4 การลดของเตรียมเกินเทียบกับ MA"))
A(table(["โมเดล", "ลดของเตรียมเกิน (จาน)", "ของขาดเทียบ MA", "ลดวัตถุดิบเตรียมเกิน (g / ml)"],
        [[NAMES[k], f"{v[0]:.2f}%", f"{v[1]:+.2f}%", f"{ing_red(k, 0):.1f}% / {ing_red(k, 1):.1f}%"]
         for k, v in R3_RED.items()],
        [2.6, 2, 1.8, 2.6], align=["left", "center", "center", "center"]))
A(p(f"ทุกโมเดลลดของเตรียมเกินได้เกิน 20% ({R3_RED['tft'][0]:.2f}–{R3_RED['ens'][0]:.2f}%) TFT มีของขาดแทบเท่ากับ MA "
    f"({R3_RED['tft'][1]:+.2f}%) และ ensemble สูงกว่าเล็กน้อย ({R3_RED['ens'][1]:+.2f}%) ส่วน LSTM มีของขาดสูงกว่า MA "
    f"{R3_RED['lstm'][1]:.2f}% เพราะยังทายต่ำกว่าจริง (bias {R3['lstm'][4]:+.2f}%) "
    "การคูณค่าพยากรณ์ด้วยตัวคูณ bias ที่เลือกจาก Validation ช่วยให้ของขาดของ TFT และ ensemble ใกล้เคียงกับ MA"))

# Chapter 6
A(h1("บทที่ 6 Evaluation"))
A(h2("6.1 ตัวชี้วัดที่ใช้และเหตุผล"))
A(table_title("ตารางที่ 6.1 ตัวชี้วัด"))
A(table(["ตัวชี้วัด", "ความหมายและเหตุผล"], [
    ["WMAPE (ตัวหลัก)", "Σ|y − ŷ| / Σ|y| พลาดไปกี่เปอร์เซ็นต์ของยอดขายจริง ไม่ระเบิดเมื่อยอดจริงเป็น 0 หรือต่ำ "
                       "และให้น้ำหนักตามปริมาณขาย จึงสะท้อนวัตถุดิบที่เตรียมผิดโดยรวม"],
    ["MAE", "พลาดเฉลี่ยกี่จานต่ออนุกรมต่อสัปดาห์ เข้าใจง่ายในหน่วยจริง"],
    ["RMSE", "ลงโทษความผิดพลาดก้อนใหญ่มากกว่า ใช้ดูว่ามีบางครั้งที่พลาดหนักหรือไม่"],
    ["Bias", "ยอดพยากรณ์รวมสูงหรือต่ำกว่ายอดจริงกี่เปอร์เซ็นต์ บอกแนวโน้มเตรียมเกินหรือขาด"],
    ["WMAPE หลายระดับ", "รวมยอดก่อนคิด WMAPE ที่ระดับเมนู ประเภทอาหาร และสาขา ให้ตรงกับระดับที่ร้านใช้วางแผน"],
    ["Waste / Shortage / Stock-out", "ผลทางธุรกิจ: เตรียมเกินเท่าไร เตรียมขาดเท่าไร และเมนูหมดบ่อยแค่ไหน"],
], [2.4, 7]))
A(p("ไม่ใช้ MAPE ธรรมดาเพราะอนุกรมยอดต่ำทำให้ค่าสูงผิดปกติเมื่อหารด้วยค่าเล็ก และไม่ใช้ accuracy เพราะโจทย์เป็น regression"))
A(h2("6.2 การเปรียบเทียบกับ Baseline และโมเดลอื่น"))
A(table_title("ตารางที่ 6.2 WMAPE บนชุดทดสอบตามระดับที่วัด (%)"))
A(table(["ระดับ", "MA", "LSTM", "TFT", "LSTM+TFT"],
        [[i, *[f"{R3_LV.loc[i, k]:.2f}" for k in ["ma", "lstm", "tft", "ens"]]] for i in R3_LV.index],
        [3, 1.4, 1.4, 1.4, 1.6], align=["left"] + ["center"] * 4))
A(image(NB / "fig6_1_levels.png", 6.3))
A(caption("ภาพที่ 6.1 WMAPE ตามระดับการรวมยอด เทียบกับเป้าหมาย 20%"))
A(table_title("ตารางที่ 6.3 สรุปผลเทียบเป้าหมาย"))
A(table(["เป้าหมาย", "ผล", "สถานะ"], [
    ["WMAPE ≤ 20% ระดับสาขา × เมนู", f"ensemble {f2(W['ens'])}%, TFT {f2(W['tft'])}%, LSTM {f2(W['lstm'])}%", "ยังไม่ผ่าน"],
    ["WMAPE ≤ 20% ระดับเมนูรวมทุกสาขา", f"ensemble {f2(LVM['ens'])}%, TFT {f2(LVM['tft'])}%, LSTM {f2(LVM['lstm'])}%", "ผ่าน"],
    ["ลดของเตรียมเกิน ≥ 20% เทียบ MA", f"{R3_RED['tft'][0]:.2f}–{R3_RED['ens'][0]:.2f}% โดยของขาดสูงกว่า MA "
     f"{R3_RED['tft'][1]:+.2f}% (TFT) ถึง {R3_RED['lstm'][1]:+.2f}% (LSTM)", "ผ่านเกือบครบ"],
    ["ดีกว่า Baseline", f"WMAPE ลดลง {W['ma'] - W['lstm']:.1f}–{W['ma'] - W['ens']:.1f} จุด, MAE ลดลง "
     f"{(1 - R3['lstm'][1] / R3['ma'][1]) * 100:.0f}–{(1 - R3['ens'][1] / R3['ma'][1]) * 100:.0f}%", "ผ่าน"],
], [3.2, 4.5, 1.6], align=["left", "left", "center"]))
A(p("ทั้งสองโมเดล Deep Learning ดีกว่า MA ชัดเจนทุกตัวชี้วัด เพราะรู้ราคาและโปรโมชันของสัปดาห์ที่พยากรณ์ "
    f"TFT ดีกว่า LSTM ({f2(W['tft'])}% เทียบ {f2(W['lstm'])}%) และ RMSE ต่ำกว่าชัดเจน ({R3['tft'][2]:.2f} เทียบ {R3['lstm'][2]:.2f}) "
    "แปลว่า TFT พลาดก้อนใหญ่น้อยกว่า ซึ่งน่าจะมาจากข้อมูลคงที่และ attention ส่วน ensemble ได้ WMAPE ดีที่สุด "
    f"และดีที่สุดเกือบทุกระดับที่รวมยอด (เช่น ระดับเมนู {f2(LVM['ens'])}%) เพราะความผิดพลาดของสองโมเดลหักล้างกันบางส่วน "
    f"ยกเว้นระดับสาขาที่ TFT ดีที่สุด ({R3_LV.loc['สาขา (รวมทุกเมนู)', 'tft']:.2f}%) "
    "เมื่อรวมยอดระดับเมนูหรือประเภทอาหาร ความผิดพลาดของแต่ละสาขาหักล้างกัน WMAPE จึงต่ำกว่า 20%"))
A(h2("6.3 วิเคราะห์ตัวอย่างที่ทายผิด"))
A(h3("(1) แยกตามประเภทอาหาร"))
A(image(NB / "fig6_2_category.png", 5.6, max_h_in=6.2))
A(caption("ภาพที่ 6.2 WMAPE บนชุดทดสอบแยกตามประเภทอาหาร (เส้นประ = เป้าหมาย 20%)"))
A(p("ประเภทที่พลาดมากคือ Seafood, Biryani, Pasta และ Fish (WMAPE ของ ensemble ราว 39–45%) ซึ่งเป็นเมนูยอดต่ำและผันผวน "
    "ส่วน Beverages ซึ่งมียอดสูงและสม่ำเสมอพลาดน้อยที่สุด (ราว 22%) และ Sandwich, Rice Bowl, Extras อยู่ราว 25% "
    "โมเดลช่วยได้มากที่สุดในประเภทที่ MA พลาดหนัก เช่น Seafood (MA 80%), Sandwich (57%) และ Rice Bowl (44%) "
    "ส่วน Soup, Starters และ Extras โมเดลไม่ดีกว่า MA เพราะยอดสม่ำเสมอจน MA ก็ทำได้ดี"))
A(h3("(2) แยกตามขนาดอนุกรม"))
A(table_title("ตารางที่ 6.4 WMAPE (%) แยกตามขนาดอนุกรม (แบ่ง 4 กลุ่มตามยอดรวมในชุดทดสอบ)"))
A(table(["ขนาดอนุกรม", "สัดส่วนยอดรวม", "MA", "LSTM", "TFT", "LSTM+TFT"],
        [[i, f"{size.loc[i, 'share']:.1f}%", *[f"{size.loc[i, k]:.1f}" for k in ORDER]] for i in size.index],
        [2.4, 1.8, 1.2, 1.2, 1.2, 1.5], align=["left"] + ["center"] * 5))
A(image(NB / "fig6_3_size.png", 6.0))
A(caption("ภาพที่ 6.3 WMAPE แยกตามขนาดอนุกรม"))
q1, q4 = size.index[0], size.index[-1]
A(p(f"อนุกรมเล็กพลาดสูงถึง {size.loc[q1, 'lstm']:.0f}–{size.loc[q1, 'tft']:.0f}% "
    f"แต่มีสัดส่วนเพียง {size.loc[q1, 'share']:.0f}% ของยอดรวม ส่วนอนุกรมใหญ่ซึ่งมีสัดส่วน "
    f"{size.loc[q4, 'share']:.0f}% พลาดราว {size.loc[q4, 'tft']:.1f}–{size.loc[q4, 'lstm']:.1f}% "
    "ดังนั้นการลด WMAPE ภาพรวมให้ถึง 20% ต้องปรับปรุงอนุกรมขนาดกลางและใหญ่เป็นหลัก"))
A(h3("(3) แยกตามสัปดาห์และกรณีที่พลาดมากที่สุด"))
A(image(NB / "fig6_4_weekly.png", 6.3))
A(caption("ภาพที่ 6.4 WMAPE รายสัปดาห์ในชุดทดสอบ"))
A(table_title("ตารางที่ 6.5 แถวที่ TFT พลาดมากที่สุด (จาน)"))
A(table(["สัปดาห์", "สาขา", "เมนู", "ประเภท", "ยอดจริง", "MA", "LSTM", "TFT", "Ensemble"],
        [[str(r.week), str(r.center_id), str(r.meal_id), r.category, num(r.actual), num(r.pred_ma), num(r.pred_lstm),
          num(r.pred_tft), num(r.pred_ens)] for r in worst.itertuples()],
        [0.9, 0.8, 0.8, 1.6, 1, 0.9, 0.9, 0.9, 1.1], align=["center"] * 3 + ["left"] + ["right"] * 5))
A(items([
    "ความผิดพลาดของ ensemble อยู่ในช่วง 22.7–29.9% ทุกสัปดาห์ ขณะที่ MA แกว่ง 32–45% "
    "แสดงว่าโมเดลรับมือกับการเปลี่ยนราคา/โปรโมชันได้ดีกว่า แต่ทุกโมเดลยังแย่ลงพร้อมกันในบางสัปดาห์ (เช่น 145) "
    "ซึ่งน่าจะเป็นสัปดาห์ที่มีปัจจัยภายนอกร่วมกัน",
    "กรณีพลาดมากที่สุดส่วนใหญ่เป็นสัปดาห์ที่มีโปรโมชัน (emailer และ homepage พร้อมลดราคา) โมเดลรู้ว่ายอดจะพุ่ง "
    "ซึ่ง MA ทำไม่ได้ แต่กะขนาดผิด บางครั้งทายสูงเกิน เช่น Salad ของสาขา 13 สัปดาห์ 144 ยอดจริง 1,106 จาน TFT ทาย 2,547 "
    "และบางครั้งทายต่ำ เช่น Pizza ของสาขา 89 สัปดาห์ 141 ยอดจริง 2,174 จาน TFT ทาย 921 แสดงว่าผลของโปรโมชันต่างกันมาก"
    "ตามเมนูและสาขา",
    "อีกกลุ่มคือยอดพุ่งโดยไม่มีโปรโมชันในข้อมูล เช่น Beverages ของสาขา 42 สัปดาห์ 143 ยอดจริง 1,376 จาน "
    "จากปกติราว 80–220 จาน ทุกโมเดลรวมถึง MA ทายต่ำ แสดงว่ามีปัจจัยที่ไม่อยู่ในข้อมูล เช่น เทศกาล งานเลี้ยง หรือโปรโมชันนอกระบบ",
]))
A(h2("6.4 การแก้ปัญหาตาม Challenges"))
A(p("ระหว่างพัฒนา ทีมพบปัญหา 4 ข้อ (challenges) จึงปรับโมเดลตามตารางนี้ โดยเลือกทุกค่าที่ปรับจากชุด Validation เท่านั้น "
    "คอลัมน์ขวาคือผลของโมเดลสุดท้ายบนชุดทดสอบ"))
wkdf = pd.read_csv(FIG / "weekly.csv", index_col=0)
A(table_title("ตารางที่ 6.6 Challenges วิธีแก้ และผลของโมเดลสุดท้าย"))
A(table(["Challenge", "วิธีแก้", "ผลของโมเดลสุดท้าย"], [
    ["1. WMAPE ยังห่างเป้า 20%", f"เพิ่มตัวแปรบริบทโปรโมชัน 3 ตัว (หัวข้อ 3.2) และ ensemble ถ่วงน้ำหนัก {ENS_W:.1f} / {1 - ENS_W:.1f}",
     f"สาขา × เมนู {f2(W['ens'])}% (ยังไม่ผ่าน) · ระดับเมนู {f2(LVM['ens'])}% (ผ่าน)"],
    ["2. ทายต่ำกว่าจริง ทำให้ของขาดสูง", f"คูณค่าพยากรณ์ด้วยตัวคูณ bias (LSTM ×{TR['lstm']['bias_factor']:.2f}, "
     f"TFT ×{TR['tft']['bias_factor']:.2f})",
     f"bias TFT {R3['tft'][4]:+.2f}% · ของขาดเทียบ MA: TFT {R3_RED['tft'][1]:+.2f}%, ensemble {R3_RED['ens'][1]:+.2f}%"],
    ["3. เมนูยอดสูงพลาดมาก", "ตัวแปรบริบทโปรโมชัน (ยอดสูงมักมาพร้อมโปรโมชัน)",
     f"RMSE ÷ MAE ของ ensemble {R3['ens'][2] / R3['ens'][1]:.2f}"],
    ["4. ความแม่นยำแกว่งรายสัปดาห์", "ensemble ลดความแปรปรวนของแต่ละโมเดล",
     f"ensemble {wkdf['ens'].min():.1f}–{wkdf['ens'].max():.1f}% (MA {wkdf['ma'].min():.1f}–{wkdf['ma'].max():.1f}%)"],
], [2.6, 3.4, 3.4], align=["left", "left", "left"]))
A(items([
    f"**ข้อ 2 ได้ผลชัดที่สุด:** ของขาดของ TFT แทบเท่ากับ MA ({R3_RED['tft'][1]:+.2f}%) ยกเว้น LSTM ที่ยังทายต่ำ "
    f"(bias {R3['lstm'][4]:+.2f}%) ของขาดจึงสูงกว่า MA {R3_RED['lstm'][1]:.2f}%",
    "**ข้อ 1 และ 3 ยังไม่หมดไป:** ตัวแปรบริบทโปรโมชันช่วยได้ไม่มากที่ระดับสาขา × เมนู "
    "และความผิดพลาดก้อนใหญ่ยังมาจากสัปดาห์ที่มีโปรโมชันหรือยอดพุ่ง (หัวข้อ 6.3)",
    "**ข้อ 4:** ensemble นิ่งกว่า MA ทุกสัปดาห์ แต่ทุกโมเดลยังแย่ลงพร้อมกันในบางสัปดาห์",
]))
A(h2("6.5 ข้อจำกัด"))
A(items([
    f"WMAPE ระดับสาขา × เมนูยังไม่ถึงเป้าหมาย 20% (ดีที่สุด {f2(W['ens'])}%)",
    "ผลของโปรโมชันต่างกันมากตามเมนูและสาขา โมเดลจึงยังกะขนาดยอดในสัปดาห์โปรโมชันผิดได้ทั้งสองทาง",
    f"ของขาดของ ensemble ยังสูงกว่า MA เล็กน้อย ({R3_RED['ens'][1]:+.2f}%) และของ LSTM สูงกว่าชัดเจน ({R3_RED['lstm'][1]:+.2f}%) "
    "และ prep factor ที่เลือกจาก Validation ได้ 1.000 ทุกโมเดล",
    "accuracy ราย epoch เป็นค่าประมาณจาก loss ไม่ใช่ WMAPE ที่คำนวณจากการพยากรณ์จริง",
    "สูตรอาหารเป็นสูตรสมมติ ปริมาณวัตถุดิบจึงใช้เปรียบเทียบได้แต่ไม่ใช่ค่าจริงของร้าน",
    "ข้อมูลเป็นรายสัปดาห์ ไม่มีข้อมูลรายวัน วันหยุด หรือสภาพอากาศ และเป็นข้อมูลของบริษัทเดียว",
    "ยังไม่ได้ปรับ hyperparameter อย่างเป็นระบบ (ใช้ค่าตั้งต้นที่เหมาะสมเพียงชุดเดียว)",
]))

# Chapter 7
A(h1("บทที่ 7 Conclusion"))
A(h2("7.1 สรุปผล"))
A(p("โครงงานนี้พัฒนาระบบพยากรณ์ยอดสั่งรายเมนูล่วงหน้า 1 สัปดาห์ด้วย LSTM และ TFT บนข้อมูล 3,597 อนุกรม "
    "พร้อมแอป Streamlit ที่แปลงผลพยากรณ์เป็น Prep List และ Shopping List โมเดลสุดท้ายใช้ L1 loss "
    "กับยอดสั่งที่ปรับสเกลรายอนุกรม ตัวแปรบริบทโปรโมชัน การปรับ bias และ ensemble ถ่วงน้ำหนัก "
    f"บนชุดทดสอบ ensemble ได้ WMAPE {f2(W['ens'])}% TFT ได้ {f2(W['tft'])}% และ LSTM ได้ {f2(W['lstm'])}% "
    f"ดีกว่า Moving Average ({f2(W['ma'])}%) ราว 11 จุด เป้าหมาย WMAPE ≤ 20% ผ่านที่ระดับเมนูรวมทุกสาขา "
    f"({f2(LVM['ens'])}–{f2(LVM['lstm'])}%) แต่ยังไม่ผ่านที่ระดับสาขา × เมนู ด้านธุรกิจ การเตรียมตามผลพยากรณ์ลดของเตรียมเกินได้ "
    f"{R3_RED['tft'][0]:.1f}–{R3_RED['ens'][0]:.1f}% โดยของขาดของ TFT แทบเท่ากับ MA ({R3_RED['tft'][1]:+.2f}%)"))
A(h2("7.2 ข้อจำกัด"))
A(p("ความแม่นยำระดับสาขา × เมนูยังไม่ถึงเป้าหมาย โมเดลกะขนาดยอดในสัปดาห์โปรโมชันและสัปดาห์ที่ยอดพุ่งผิด "
    "ของขาดของ ensemble ยังสูงกว่า MA เล็กน้อย และการจำลองวัตถุดิบใช้สูตรสมมติ (รายละเอียดในหัวข้อ 6.5)"))
A(h2("7.3 แนวทางพัฒนาต่อ"))
A(items([
    "เพิ่มตัวแปรที่อธิบายขนาดของผลโปรโมชัน เช่น ยอดในโปรโมชันครั้งก่อนของเมนูเดียวกัน เพื่อลดความผิดพลาดในสัปดาห์โปรโมชัน",
    "พยากรณ์แบบช่วง (quantile / pinball loss) แล้วเลือกเตรียมที่ quantile ประมาณ 0.6–0.7 เพื่อคุมของขาดโดยตรง",
    "เพิ่มตัวแปรวันหยุด เทศกาล และสภาพอากาศ และทดลองข้อมูลรายวันถ้ามี",
    "ปรับ hyperparameter อย่างเป็นระบบ (เช่น Optuna)",
    "ปรับผลพยากรณ์ให้สอดคล้องกันทุกระดับ (hierarchical reconciliation) ระหว่างสาขา เมนู และประเภทอาหาร",
    "ใช้สูตรอาหารและข้อมูลวัตถุดิบเหลือจริงจากร้านเพื่อวัดผลทางธุรกิจที่แท้จริง",
]))

# References
A(para("เอกสารอ้างอิง", jc="center", size=H1, bold=True, after=200, page_break=True, outline=0))
refs = [
    "Kannan Aikkal. Food Demand Forecasting (ชุดข้อมูล). Kaggle. https://www.kaggle.com/datasets/kannanaikkal/food-demand-forecasting",
    "Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735–1780.",
    "Lim, B., Arık, S. Ö., Loeff, N. and Pfister, T. (2021). Temporal Fusion Transformers for interpretable multi-horizon "
    "time series forecasting. International Journal of Forecasting, 37(4), 1748–1764.",
    "Herzen, J. et al. (2022). Darts: User-Friendly Modern Machine Learning for Time Series. "
    "Journal of Machine Learning Research, 23(124), 1–6. https://unit8co.github.io/darts/",
    "Kingma, D. P. and Ba, J. (2015). Adam: A Method for Stochastic Optimization. ICLR 2015.",
    "Paszke, A. et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 2019.",
    "Streamlit Documentation. https://docs.streamlit.io",
]
for i, r in enumerate(refs, 1):
    A(para(f"{i}. {r}", jc="left", ind_left=720, hanging=720))

NEW_BODY = "".join(B)


# ---------- assemble ----------
def main(src, dst):
    zin = zipfile.ZipFile(src)
    doc = zin.read("word/document.xml").decode("utf-8")
    head, body = doc[: doc.find("<w:body>") + len("<w:body>")], doc[doc.find("<w:body>") + len("<w:body>"):]
    blocks = [m for m in re.finditer(r"<w:p[ >].*?</w:p>|<w:p/>|<w:tbl>.*?</w:tbl>", body, re.S)]
    texts = ["".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", m.group(0))) for m in blocks]
    abstract = next(i for i, x in enumerate(texts) if x.strip() == "บทคัดย่อ")
    tbl = next(i for i, m in enumerate(blocks)  # the contribution table (the input may already be a full report)
               if m.group(0).startswith("<w:tbl>") and "รหัสนักศึกษา" in texts[i])
    sect = body[body.rfind("<w:sectPr"):]
    cover = [m.group(0) for m in blocks[:abstract]]
    # drop trailing empty paragraphs of the cover (the abstract starts on a new page)
    while cover and not re.search(r"<w:t[ >]|<w:drawing", cover[-1]):
        cover.pop()
    cover = [c.replace("อาจาร์ย", "อาจารย์") for c in cover]
    clip = para([("ลิงก์คลิปนำเสนอ: ", "b")] + ["[ใส่ลิงก์ YouTube / Google Drive]"], jc="center", before=240)
    clip = clip.replace(run("[ใส่ลิงก์ YouTube / Google Drive]"),
                        run("[ใส่ลิงก์ YouTube / Google Drive]", highlight="yellow"))
    appendix = (para("ภาคผนวก: ตารางแสดงการมีส่วนร่วมของสมาชิก", jc="center", size=H1, bold=True, after=200,
                     page_break=True, outline=0) + re.sub(r"<w:tblpPr[^>]*/>", "", blocks[tbl].group(0)) + para(""))
    # put the clip link on the cover in place of one of the empty lines below the instructor's name
    empties = [i for i, c in enumerate(cover) if i > 14 and not re.search(r"<w:t[ >]|<w:drawing", c)]
    if not any("ลิงก์คลิปนำเสนอ" in c for c in cover):
        cover[empties[0]] = clip
    new_doc = head + "".join(cover) + NEW_BODY + appendix + sect

    rels = zin.read("word/_rels/document.xml.rels").decode("utf-8")
    rels = re.sub(r'<Relationship Id="rIdRep\d+"[^>]*/>', "", rels)  # links from an earlier run of this script
    add = "".join(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
                  f'relationships/image" Target="media/{name}"/>' for rid, name, _ in IMAGES)
    rels = rels.replace("</Relationships>", add + "</Relationships>")
    ct = zin.read("[Content_Types].xml").decode("utf-8")
    if 'Extension="png"' not in ct:
        ct = ct.replace("<Default ", '<Default Extension="png" ContentType="image/png"/><Default ', 1)

    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename.endswith("/") or item.filename.startswith("word/media/report_"):
                continue  # folder entries, and images from an earlier run of this script (rewritten below)
            data = zin.read(item.filename)
            if item.filename == "word/document.xml":
                data = new_doc.encode("utf-8")
            elif item.filename == "word/_rels/document.xml.rels":
                data = rels.encode("utf-8")
            elif item.filename == "[Content_Types].xml":
                data = ct.encode("utf-8")
            zout.writestr(item, data)
        for _, name, path in IMAGES:
            zout.write(path, f"word/media/{name}")
    print("wrote", dst, "| images", len(IMAGES), "| cover blocks", len(cover))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
