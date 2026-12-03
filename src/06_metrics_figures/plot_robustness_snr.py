# -*- coding: utf-8 -*-
"""Supplementary robustness figure: 9 conditions (8 SNR + RIR), mean +/- population SD.

Reads results/robustness_snr_per_fold.csv (five folds, perturbation on test folds
only). Replaces the earlier five-condition bar chart. Anonymous: no author info.
"""
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
CSV = REPO / "results" / "robustness_snr_per_fold.csv"
OUT = REPO / "results" / "figs"
OUT.mkdir(parents=True, exist_ok=True)

CONDS = ["clean", "snr20dB", "snr10dB", "snr5dB", "snr0dB",
         "snr-5dB", "snr-10dB", "snr-20dB", "rir"]
LABELS = ["Clean", "+20", "+10", "+5", "0", "-5", "-10", "-20", "RIR"]

data = defaultdict(list)
for r in csv.DictReader(open(CSV, encoding="utf-8")):
    data[(r["feat"], r["condition"])].append(float(r["accuracy_pct"]))

def series(feat):
    m, s = [], []
    for c in CONDS:
        v = data[(feat, c)]
        m.append(st.mean(v))
        s.append(st.pstdev(v))
    return m, s

mel_m, mel_s = series("mel")
mfcc_m, mfcc_s = series("mfcc")

BLUE, RED = "#1f77b4", "#d62728"
x = np.arange(len(CONDS))

fig, ax = plt.subplots(figsize=(6.6, 3.4), dpi=300)
ax.errorbar(x, mel_m, yerr=mel_s, marker="o", ms=7, lw=1.8, capsize=3,
            color=BLUE, label="log-mel-CNN", elinewidth=1.0, ecolor="#6fa8dc")
ax.errorbar(x, mfcc_m, yerr=mfcc_s, marker="o", ms=7, lw=1.8, capsize=3,
            color=RED, label="MFCC-CNN", elinewidth=1.0, ecolor="#e08a8a")
ax.axhline(2, color="gray", ls="--", lw=1, label="chance (2%)")

ax.set_xticks(x)
ax.set_xticklabels(LABELS, fontsize=8)
ax.set_xlabel("Condition (SNR in dB; RIR = fixed room impulse response)", fontsize=9)
ax.set_ylabel("Empirical accuracy (%)", fontsize=9)
ax.set_title("Robustness sweep, mean ± population SD over five folds", fontsize=9.5)
ax.set_ylim(0, 62)
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=8, loc="upper right")

fig.tight_layout()
out = OUT / "fig4_robustness.png"
fig.savefig(out, dpi=300, facecolor="white")
print("saved", out)
for c, a, b in zip(CONDS, mel_m, mfcc_m):
    print(f"{c:10s} mel {a:5.1f}  mfcc {b:5.1f}")
