# -*- coding: utf-8 -*-
"""Dimension-curve figure: accuracy / macro-F1 vs mel band count.

Reads results/dimcurve_summary.csv (Stage 3, 3 seeds x 5 folds, n=15 per band).
Accuracy and macro-F1 are plotted with sample SD error bars. Adjacent-band
contrasts are non-significant after correction; the curve is descriptive.
"""
import os
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---- paths (run from repository root; override for preview) ----
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
SUMMARY = Path(os.environ.get(
    "DIMCURVE_CSV",
    REPO / "results" / "dimcurve_summary.csv"))
OUT_DIR = Path(os.environ.get("FIG_DIR", REPO / "results" / "figs"))
OUT_DIR.mkdir(parents=True, exist_ok=True)

rows = []
with open(SUMMARY, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        rows.append({
            "dim": int(r["dim"]),
            "acc": float(r["acc_mean"]), "acc_sd": float(r["acc_sd"]),
            "f1": float(r["f1_mean"]), "f1_sd": float(r["f1_sd"]),
        })
rows.sort(key=lambda d: d["dim"])

bands = [r["dim"] for r in rows]
acc = np.array([r["acc"] for r in rows])
acc_sd = np.array([r["acc_sd"] for r in rows])
f1 = np.array([r["f1"] for r in rows])
f1_sd = np.array([r["f1_sd"] for r in rows])

C_ACC = "#4C93C5"   # blue, matches log-mel series in the robustness figure
C_F1 = "#F08A32"    # orange

fig, ax = plt.subplots(figsize=(3.3, 1.55), dpi=300)

ax.errorbar(bands, acc, yerr=acc_sd, fmt="-o", color=C_ACC,
            ecolor="#444444", elinewidth=0.9, capsize=3, markersize=5,
            linewidth=1.4, label="Accuracy")
ax.errorbar(bands, f1, yerr=f1_sd, fmt="--s", color=C_F1,
            ecolor="#444444", elinewidth=0.9, capsize=3, markersize=5,
            linewidth=1.4, label="Macro-F1")

ax.set_xticks(bands)
ax.set_xlabel("Mel filter bands", fontsize=8.5)
ax.set_ylabel("Score (%)", fontsize=8.5)
ax.set_ylim(45, 65)
ax.grid(axis="y", alpha=0.3)
ax.tick_params(labelsize=8)
ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9)

fig.tight_layout()
out = OUT_DIR / "dimcurve.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved:", out)

# print the plotted table for cross-check
for r in rows:
    print(f"bands={r['dim']:3d}  Acc={r['acc']:.2f}±{r['acc_sd']:.2f}  "
          f"F1={r['f1']:.2f}±{r['f1_sd']:.2f}")
