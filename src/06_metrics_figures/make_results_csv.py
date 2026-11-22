"""Turn the metric summary written by ``final_metrics.py`` into tidy CSV files.

Outputs (in ``results/``):
    per_fold.csv      one row per pipeline and fold
    summary.csv       one row per pipeline (means, pooled metrics, ECE)
    (experiment_log.csv is maintained by hand -- it maps each number to its script and log)

Usage:
    python src/06_metrics_figures/make_results_csv.py
"""
import csv
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT  # noqa: E402

SRC = OUT / "metrics_summary.txt"
PIPELINES = {
    "mel-CNN": "mel_cnn",
    "MFCC-CNN": "mfcc_cnn",
    "LR(mel)": "lr_mel",
    "LR(MFCC)": "lr_mfcc",
    "YAMNet+MLP": "yamnet_mlp",
}

FLT = r"(-?\d+\.\d+)"


def parse(text):
    blocks = re.split(r"^--- (.+?) ---$", text, flags=re.M)
    out = {}
    for i in range(1, len(blocks) - 1, 2):
        name, body = blocks[i].strip(), blocks[i + 1]
        key = PIPELINES.get(name)
        if key is None:
            continue
        acc = re.search(r"逐折准确率:\s*([\d. ]+)\s+（均值\s*" + FLT + r"%\s*±\s*" + FLT, body)
        f1 = re.search(r"逐折 Macro-F1:\s*([\d. ]+)\s+（均值\s*" + FLT, body)
        pooled = re.search(r"合并五折\(\d+条\):\s*Acc " + FLT + r"%\s+Macro-F1 " + FLT + r"%\s+ECE " + FLT, body)
        ep = re.search(r"best epoch（各折）:\s*\[([\d, ]+)\]", body)
        if not (acc and f1 and pooled):
            raise ValueError("cannot parse block: %s" % name)
        folds = [float(x) for x in acc.group(1).split()]
        f1s = [float(x) for x in f1.group(1).split()]
        epochs = [int(x) for x in ep.group(1).split(",")] if ep else [None] * len(folds)
        if len(folds) != 5 or len(f1s) != 5:
            raise ValueError("expected five folds in block: %s" % name)
        out[key] = dict(label=name, folds=folds, f1s=f1s, epochs=epochs,
                        acc_mean=float(acc.group(2)), acc_sd=float(acc.group(3)),
                        f1_mean=float(f1.group(2)),
                        pooled_acc=float(pooled.group(1)), pooled_f1=float(pooled.group(2)),
                        ece=float(pooled.group(3)))
    return out


def main():
    if not SRC.exists():
        raise FileNotFoundError("%s missing -- run final_metrics.py report first" % SRC)
    data = parse(SRC.read_text(encoding="utf-8"))

    with open(OUT / "per_fold.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pipeline", "fold", "accuracy_pct", "macro_f1_pct", "best_epoch"])
        for key, d in data.items():
            for k in range(5):
                w.writerow([key, k + 1, d["folds"][k], d["f1s"][k], d["epochs"][k] if d["epochs"][k] is not None else ""])

    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pipeline", "accuracy_mean_pct", "accuracy_sd_pct", "macro_f1_mean_pct",
                    "pooled_accuracy_pct", "pooled_macro_f1_pct", "ece_pct_10bins"])
        for key, d in data.items():
            w.writerow([key, d["acc_mean"], d["acc_sd"], d["f1_mean"],
                        d["pooled_acc"], d["pooled_f1"], d["ece"]])

    for key, d in data.items():
        print("%-12s acc %.1f +/- %.1f  pooled acc %.1f  pooled F1 %.1f  ECE %.2f"
              % (key, d["acc_mean"], d["acc_sd"], d["pooled_acc"], d["pooled_f1"], d["ece"]))
    print("written:", OUT / "per_fold.csv", "|", OUT / "summary.csv")


if __name__ == "__main__":
    main()
