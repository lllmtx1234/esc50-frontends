# -*- coding: utf-8 -*-
"""Figure 4: robustness under noise and reverberation.

Accuracy and drop per condition, mean +/- population SD over the five folds.
Reads the robustness logs written by src/05_perturbation/*.py.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import os, re, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = os.path.join(OUT, "figs")
os.makedirs(FIG_DIR, exist_ok=True)

LOGS = {
    "log-mel": os.path.join(REPO, "logs", "run_robustness_mel.txt"),
    "MFCC": os.path.join(REPO, "logs", "run_robustness_mfcc.txt"),
}
CONDS = ["clean", "snr10dB", "snr0dB", "snr-5dB", "rir"]
LABELS = ["Clean", "SNR\n+10 dB", "SNR\n0 dB", "SNR\n−5 dB", "Reverb\n(fixed RIR)"]


def parse(path, tag):
    out = {c: [] for c in CONDS}
    pat = re.compile(r"\[%s\]\[(%s)\]\s*fold\d+\s*测试准确率:\s*([0-9.]+)%%" % (tag, "|".join(map(re.escape, CONDS))))
    for line in open(path, encoding="utf-8", errors="ignore"):
        m = pat.search(line)
        if m:
            out[m.group(1)].append(float(m.group(2)))
    return out


data = {"log-mel": parse(LOGS["log-mel"], "mel"), "MFCC": parse(LOGS["MFCC"], "mfcc")}
for k, v in data.items():
    print(k, {c: (len(v[c]), round(statistics.mean(v[c]), 2), round(statistics.pstdev(v[c]), 2)) for c in CONDS})

colors = {"log-mel": "#4C93C5", "MFCC": "#F08A32"}
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), dpi=300)
x = np.arange(len(CONDS))
w = 0.38

ax = axes[0]
for i, k in enumerate(["log-mel", "MFCC"]):
    m = [statistics.mean(data[k][c]) for c in CONDS]
    s = [statistics.pstdev(data[k][c]) for c in CONDS]
    ax.bar(x + (i - 0.5) * w, m, w, yerr=s, capsize=3, color=colors[k], label=k,
           edgecolor="black", linewidth=0.6, error_kw={"elinewidth": 0.9, "ecolor": "#444444"})
ax.axhline(2, color="gray", ls="--", lw=1, label="chance (2%)")
ax.set_xticks(x); ax.set_xticklabels(LABELS, fontsize=7.5)
ax.set_ylabel("Test accuracy (%)", fontsize=7.5)
ax.set_title("Accuracy per condition (mean ± population SD, 5 folds)", fontsize=8.5)
ax.set_ylim(0, 62); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=7, loc="upper right")

ax = axes[1]
for i, k in enumerate(["log-mel", "MFCC"]):
    base = statistics.mean(data[k]["clean"])
    d = [statistics.mean(data[k][c]) - base for c in CONDS]
    ax.bar(x + (i - 0.5) * w, d, w, color=colors[k], label=k, edgecolor="black", linewidth=0.6)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(LABELS, fontsize=7.5)
ax.set_ylabel("Δ accuracy vs clean (pp)", fontsize=7.5)
ax.set_title("Drop relative to the clean condition", fontsize=8.5)
ax.set_ylim(-58, 4); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=7, loc="lower left")

fig.suptitle("Robustness to additive noise and reverberation (E08): perturbation applied to test folds only",
             fontsize=9)
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = os.path.join(FIG_DIR, "fig4_robustness.png")
fig.savefig(out, dpi=300, facecolor="white")
print("saved", out)
