"""Charts for the written report, from artifacts/test_predictions.csv + metrics.json.

Run: .venv/Scripts/python scripts/make_report_figures.py  -> docs/report_figures/*.png
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


ART = ROOT / "artifacts"
OUT = ROOT / "docs" / "report_figures"
OUT.mkdir(parents=True, exist_ok=True)

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"actual": INK, "ma": "#257de0", "lstm": "#f47230", "tft": "#00b894", "ens": "#f2a600"}
NAME = {"actual": "Actual", "ma": "MA (k=12)", "lstm": "LSTM", "tft": "TFT", "ens": "LSTM+TFT"}
plt.rcParams.update({
    "font.family": "Leelawadee UI", "font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
})

m = json.loads((ART / "metrics.json").read_text(encoding="utf-8"))
t = pd.read_csv(ART / "test_predictions.csv")
if "pred_ens" not in t:  # older runs: plain average
    t["pred_ens"] = (t.pred_lstm + t.pred_tft) / 2
MODELS = ["ma", "lstm", "tft", "ens"]


def wm(a, p):
    return np.abs(a - p).sum() / np.abs(a).sum() * 100


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def bars(ax, cats, series, horizontal=False, fmt="{:.1f}"):
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(cats))
    for i, (k, vals) in enumerate(series.items()):
        pos = x - 0.4 + w * (i + 0.5)
        if horizontal:
            b = ax.barh(pos, vals, height=w * 0.92, color=COL[k], label=NAME[k])
        else:
            b = ax.bar(pos, vals, width=w * 0.92, color=COL[k], label=NAME[k])
        if fmt:
            ax.bar_label(b, labels=[fmt.format(v) for v in vals], padding=2, fontsize=8, color=INK)
    (ax.set_yticks if horizontal else ax.set_xticks)(x, cats)


# 1) total weekly orders, actual vs forecasts
agg = t.groupby("week")[["actual"] + [f"pred_{k}" for k in MODELS]].sum() / 1e3
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(agg.index, agg.actual, color=INK, lw=2.5, marker="o", ms=6, label="Actual")
for k, ls in zip(MODELS, ["--", "-", "-", ":"]):
    ax.plot(agg.index, agg[f"pred_{k}"], color=COL[k], lw=2, ls=ls, marker="o", ms=4, label=NAME[k])
ax.set(xlabel="สัปดาห์ (ชุดทดสอบ)", ylabel="ยอดสั่งรวม (พันจาน)", xticks=agg.index)
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.13))
save(fig, "fig_weekly_total.png")

# 2) four largest series
top = t.groupby(["center_id", "meal_id"]).actual.sum().nlargest(4).index
fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
for ax, (c, mm) in zip(axes.ravel(), top):
    s = t[(t.center_id == c) & (t.meal_id == mm)].set_index("week")
    ax.plot(s.index, s.actual, color=INK, lw=2.5, marker="o", ms=5, label="Actual")
    for k, ls in zip(MODELS, ["--", "-", "-", ":"]):
        ax.plot(s.index, s[f"pred_{k}"], color=COL[k], lw=1.8, ls=ls, marker="o", ms=3, label=NAME[k])
    cat = s.category.iloc[0]
    ax.set_title(f"สาขา {c} / เมนู {mm} ({cat})", fontsize=11, color=INK)
for ax in axes[1]:
    ax.set_xlabel("สัปดาห์")
for ax in axes[:, 0]:
    ax.set_ylabel("ยอดสั่ง (จาน)")
axes[0, 0].legend(ncol=5, loc="upper left", bbox_to_anchor=(0, 1.32))
fig.tight_layout()
save(fig, "fig_top_series.png")

# 3) WMAPE by aggregation level
levels = {
    "สาขา × เมนู": ["center_id", "meal_id"],
    "เมนู (รวมทุกสาขา)": ["meal_id"],
    "ประเภทอาหาร × สาขา": ["category", "center_id"],
    "สาขา (รวมทุกเมนู)": ["center_id"],
}
lvl = {k: [] for k in MODELS}
for keys in levels.values():
    g = t.groupby(["week"] + keys)[["actual"] + [f"pred_{k}" for k in MODELS]].sum()
    for k in MODELS:
        lvl[k].append(wm(g.actual, g[f"pred_{k}"]))
fig, ax = plt.subplots(figsize=(9, 4))
bars(ax, list(levels), lvl)
ax.axhline(20, color=INK2, ls="--", lw=1.2)
ax.text(3.45, 20.8, "เป้าหมาย 20%", ha="right", color=INK2, fontsize=9)
ax.set(ylabel="WMAPE บนชุดทดสอบ (%)")
ax.legend(ncol=4, loc="upper right")
save(fig, "fig_levels.png")
pd.DataFrame(lvl, index=list(levels)).round(2).to_csv(OUT / "levels.csv")

# 4) WMAPE by category
cat = pd.DataFrame({k: pd.Series(m["models"][k]["wmape_by_category"]) * 100 for k in MODELS})
cat = cat.sort_values("ens", ascending=False)
fig, ax = plt.subplots(figsize=(8, 8.5))
bars(ax, list(cat.index), {k: cat[k].values for k in MODELS}, horizontal=True, fmt="{:.0f}")
ax.invert_yaxis()
ax.axvline(20, color=INK2, ls="--", lw=1.2)
ax.set(xlabel="WMAPE บนชุดทดสอบ (%)")
ax.grid(axis="y", visible=False)
ax.legend(ncol=2, loc="lower right")
save(fig, "fig_category.png")
cat.round(2).to_csv(OUT / "category.csv")

# 5) business simulation: waste / shortage / stock-out
b = {k: m["models"][k]["business"] for k in MODELS}
cats = ["เตรียมเกิน (waste)\n% ของยอดจริง", "เตรียมขาด (shortage)\n% ของยอดจริง", "Stock-out rate\n% ของแถว"]
ser = {k: [b[k]["waste_pct"] * 100, b[k]["shortage_pct"] * 100, b[k]["stockout_rate"] * 100] for k in b}
fig, ax = plt.subplots(figsize=(8.5, 4))
bars(ax, cats, ser)
ax.set(ylabel="%")
ax.legend(ncol=4, loc="upper left")
save(fig, "fig_business.png")

# 6) error by series size (quartiles of test volume)
vol = t.groupby(["center_id", "meal_id"]).actual.sum()
q = pd.qcut(vol, 4, labels=["เล็ก (Q1)", "กลางล่าง (Q2)", "กลางบน (Q3)", "ใหญ่ (Q4)"])
tq = t.join(q.rename("size"), on=["center_id", "meal_id"])
size = {k: [wm(g.actual, g[f"pred_{k}"]) for _, g in tq.groupby("size", observed=True)] for k in MODELS}
share = tq.groupby("size", observed=True).actual.sum() / tq.actual.sum() * 100
fig, ax = plt.subplots(figsize=(8.5, 4))
labels = [f"{s}\n{share[s]:.1f}% ของยอดรวม" for s in share.index]
bars(ax, labels, size)
ax.set(ylabel="WMAPE (%)", xlabel="ขนาด series (แบ่งตามยอดสั่งรวมในชุดทดสอบ)")
ax.legend(ncol=4, loc="upper right")
save(fig, "fig_size.png")
pd.DataFrame(size, index=share.index).assign(share=share).round(2).to_csv(OUT / "size.csv")

# 7) MA window search on validation
kc = pd.DataFrame(m["ma_k_curve"]).sort_values("k")
fig, ax = plt.subplots(figsize=(7, 3.3))
ax.plot(kc.k, kc.WMAPE * 100, color=COL["ma"], lw=2, marker="o", ms=7)
for _, r in kc.iterrows():
    ax.annotate(f"{r.WMAPE * 100:.1f}", (r.k, r.WMAPE * 100), textcoords="offset points", xytext=(0, 8),
                ha="center", fontsize=9, color=INK)
ax.set(xlabel="k (สัปดาห์ที่นำมาเฉลี่ย)", ylabel="WMAPE validation (%)", xticks=kc.k)
ax.set_ylim(kc.WMAPE.min() * 100 - 1.5, kc.WMAPE.max() * 100 + 1.5)
save(fig, "fig_ma_k.png")

# 8) per-week WMAPE + bias
wk = {k: [wm(g.actual, g[f"pred_{k}"]) for _, g in t.groupby("week")] for k in MODELS}
weeks = sorted(t.week.unique())
fig, ax = plt.subplots(figsize=(9, 3.6))
for k in wk:
    ax.plot(weeks, wk[k], color=COL[k], lw=2, marker="o", ms=5, label=NAME[k])
ax.set(xlabel="สัปดาห์", ylabel="WMAPE (%)", xticks=weeks)
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
save(fig, "fig_weekly_wmape.png")
pd.DataFrame(wk, index=weeks).round(2).to_csv(OUT / "weekly.csv")

# worst series for the error analysis table
t["abs_tft"] = (t.actual - t.pred_tft).abs()
worst = (t.groupby(["center_id", "meal_id", "category"])
          .agg(actual=("actual", "sum"), err=("abs_tft", "sum")).assign(w=lambda d: d.err / d.actual * 100))
worst.sort_values("err", ascending=False).head(8).round(1).to_csv(OUT / "worst_series.csv")
big = t.loc[t.abs_tft.nlargest(8).index, ["week", "center_id", "meal_id", "category", "actual", "pred_ma",
                                           "pred_lstm", "pred_tft", "pred_ens"]].round(0)
big.to_csv(OUT / "worst_rows.csv", index=False)
bias = {k: (t[f"pred_{k}"].sum() / t.actual.sum() - 1) * 100 for k in MODELS}
print("bias", {k: round(v, 2) for k, v in bias.items()})
print("ens test", round(wm(t.actual, t.pred_ens), 2), "MAE", round((t.actual - t.pred_ens).abs().mean(), 2),
      "RMSE", round(np.sqrt(((t.actual - t.pred_ens) ** 2).mean()), 2))


# ---------- experiment rounds (rounds 1-3 from earlier runs, round 4 = this run) ----------
rounds = ["รอบที่ 1\nlog1p + MSE", "รอบที่ 2\nL1 + Min-Max ทั้งชุด", "รอบที่ 3\nL1 + scale รายอนุกรม",
          "รอบที่ 4 (สุดท้าย)\n+ ตัวแปรโปรโมชัน + bias"]
fig, ax = plt.subplots(figsize=(9.5, 3.9))
bars(ax, rounds, {"lstm": [26.86, 26.83, 27.80, m["models"]["lstm"]["test"]["WMAPE"] * 100],
                  "tft": [27.46, 45.64, 26.81, m["models"]["tft"]["test"]["WMAPE"] * 100],
                  "ens": [np.nan, np.nan, 26.80, m["models"]["ens"]["test"]["WMAPE"] * 100]}, fmt="{:.2f}")
ax.axhline(38.20, color=COL["ma"], ls="--", lw=1.2)
ax.text(3.45, 39.2, "MA (k=12) 38.20%", ha="right", color=INK2, fontsize=9)
ax.set(ylabel="WMAPE บนชุดทดสอบ (%)", ylim=(0, 58))
ax.legend(ncol=3, loc="upper right")
save(fig, "fig_rounds.png")

# ---------- learning curves (loss and accuracy = 100 - approx. WMAPE per epoch) ----------
fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), sharex="col")
for col, k in enumerate(["lstm", "tft"]):
    h = pd.read_csv(ART / k / "history.csv")
    best = int(h.val_loss.idxmin()) + 1
    for row, (a, b, lab) in enumerate([("train_loss", "val_loss", "loss (L1 ถ่วงน้ำหนัก)"),
                                        ("train_accuracy", "val_accuracy", "accuracy = 100 − WMAPE (%)")]):
        ax = axes[row, col]
        ax.plot(h.epoch, h[a], color=COL[k], lw=2, label="train")
        ax.plot(h.epoch, h[b], color=INK, lw=2, ls="--", label="validation")
        ax.axvline(best, color=INK2, ls=":", lw=1.2)
        ax.set(ylabel=lab)
        if row == 0:
            ax.set_title(f"{NAME[k]} (epoch ที่ดีที่สุด = {best})", fontsize=11, color=INK)
            ax.legend(loc="upper right")
        else:
            ax.set_xlabel("epoch")
fig.tight_layout()
save(fig, "fig_learning_curves.png")
