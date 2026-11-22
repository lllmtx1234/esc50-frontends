# -*- coding: utf-8 -*-
"""
Progress figures from the run logs (validation curves, data efficiency, robustness).
plot_progress.py
Rebuilds the three progress figures from the raw training logs.
No values are typed by hand: everything is parsed from the .txt files.

Usage (PowerShell, from the folder that contains the logs):
    python plot_progress.py
    python src/06_metrics_figures/plot_progress.py --data-dir logs
Output: ./figs/fig1_val_curves.png, fig2_data_efficiency.png, fig3_robustness.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import argparse
import os
import re
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CURVE_FILE = "run_learning_curve.txt"
ROBUST_FILES = ["run_robustness_mel.txt", "run_robustness_mfcc.txt"]


def parse_curves(path):
    """Per-epoch validation loss and per-fold test accuracy per data fraction."""
    val = defaultdict(list)      # (fraction, feature, fold) -> [(epoch, loss)]
    acc = defaultdict(dict)      # (fraction, feature) -> {fold: accuracy}
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            m = re.search(r"\[(\d+)%\]\[(mel|mfcc)\] fold(\d) epoch (\d+)/\d+ "
                          r"val_loss=([0-9.]+)", line)
            if m:
                frac, feat, fold, ep, loss = m.groups()
                val[(int(frac), feat, int(fold))].append((int(ep), float(loss)))
                continue
            m = re.search(r"\[(\d+)%\]\[(mel|mfcc)\] fold(\d) 测试准确率: ([0-9.]+)%", line)
            if m:
                frac, feat, fold, a = m.groups()
                acc[(int(frac), feat)][int(fold)] = float(a)
    return val, acc


def parse_robustness(paths):
    """Per-condition test accuracy under perturbation."""
    out = defaultdict(dict)      # (feature, condition) -> {fold: accuracy}
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                m = re.search(r"\[(mel|mfcc)\]\[(\S+)\] fold(\d+) "
                              r"测试准确率: ([0-9.]+)%", line)
                if m:
                    feat, cond, fold, a = m.groups()
                    out[(feat, cond)][int(fold)] = float(a)
    return out


def fig1(val, outdir):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    panels = [(axes[0], "mel", "log-mel CNN", "tab:blue"),
              (axes[1], "mfcc", "MFCC CNN", "tab:orange")]
    for ax, feat, title, color in panels:
        for fold in range(1, 6):
            pts = sorted(val[(100, feat, fold)])
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts],
                    color=color, alpha=0.55, lw=1.4, label="fold %d" % fold)
        ax.set_title("%s: validation loss (full training pool)" % title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("validation cross-entropy loss")
    axes[0].legend(fontsize=8, ncol=2)
    fig.tight_layout()
    path = os.path.join(outdir, "fig1_val_curves.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def fig2(acc, outdir):
    fr = [10, 25, 50, 100]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    series = [("mel", "o", "tab:blue", "log-mel", -17),
              ("mfcc", "s", "tab:orange", "MFCC", 9)]
    for feat, mk, col, lab, dy in series:
        means = [np.mean(list(acc[(f, feat)].values())) for f in fr]
        sds = [np.std(list(acc[(f, feat)].values())) for f in fr]
        ax.errorbar(fr, means, yerr=sds, marker=mk, color=col,
                    capsize=5, lw=2.2, ms=7, label=lab)
        for x, y in zip(fr, means):
            ax.annotate("%.1f%%" % y, (x, y), textcoords="offset points",
                        xytext=(0, dy), ha="center", fontsize=10,
                        color=col, fontweight="bold")
    ax.axhline(2, ls="--", c="gray", lw=1)
    ax.text(62, 4.6, "random (2%)", fontsize=9, color="gray")
    ax.set_xlabel("training data used (% of the 4-fold pool)", fontsize=11)
    ax.set_ylabel("five-fold test accuracy (%)", fontsize=11)
    ax.set_title("Data efficiency: accuracy vs training data", fontsize=12)
    ax.set_xticks(fr)
    ax.set_xlim(4, 106)
    ax.set_ylim(0, 68)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10, loc="lower right")
    ax.tick_params(labelsize=10)
    fig.tight_layout()
    path = os.path.join(outdir, "fig2_data_efficiency.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def fig3(rob, outdir):
    conds = ["clean", "snr10dB", "snr0dB", "snr-5dB", "rir"]
    labels = ["clean", "SNR 10 dB", "SNR 0 dB", "SNR -5 dB", "reverb"]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = np.arange(len(conds))
    for feat, offset, color, lab in [("mel", -0.19, "tab:blue", "log-mel"),
                                     ("mfcc", 0.19, "tab:orange", "MFCC")]:
        vals = [np.mean(list(rob[(feat, c)].values())) for c in conds]
        ax.bar(x + offset, vals, width=0.38, label=lab, color=color)
        for i, v in enumerate(vals):
            ax.text(x[i] + offset, v + 1.3, "%.1f" % v, ha="center",
                    fontsize=9, color=color, fontweight="bold")
    ax.axhline(2, ls="--", c="gray", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 64)
    ax.set_ylabel("five-fold test accuracy (%)", fontsize=11)
    ax.set_title("Test-only perturbation robustness (E08)", fontsize=12)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=10)
    ax.tick_params(labelsize=10)
    fig.tight_layout()
    path = os.path.join(outdir, "fig3_robustness.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.dirname(os.path.abspath(__file__)),
                    help="folder containing results_day*.txt")
    ap.add_argument("--out", default="figs", help="output folder")
    args = ap.parse_args()

    outdir = args.out
    os.makedirs(outdir, exist_ok=True)

    curve_path = os.path.join(args.data_dir, CURVE_FILE)
    if not os.path.exists(curve_path):
        raise SystemExit("Cannot find %s. Pass --data-dir." % curve_path)
    val, acc = parse_curves(curve_path)
    print("parsed %d val-loss sequences, %d accuracy groups"
          % (len(val), len(acc)))

    rob_paths = [os.path.join(args.data_dir, f) for f in ROBUST_FILES]
    rob = parse_robustness(rob_paths)
    print("parsed %d robustness conditions" % len(rob))

    for p in (fig1(val, outdir), fig2(acc, outdir), fig3(rob, outdir)):
        print("saved:", p)


if __name__ == "__main__":
    main()
