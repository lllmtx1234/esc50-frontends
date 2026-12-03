# -*- coding: utf-8 -*-
"""
R6 校准分析扩展 · ECE / Brier / MCE + 温度缩放 + 可靠性图。

复用 R5 鲁棒性扫描落盘的逐条概率（一次训练，两边复用，不重训）：
  results/preds/rob_{feat}_fold{k}_clean.npz  测试折 lab / softmax prob
  results/preds/rob_{feat}_fold{k}_val.npz    验证折 lab / prob（温度缩放拟合用）

指标（五折 pooled 口径为主；折级均值另列，二者不并列）：
  - ECE：10 分箱置信度加权 |经验准确率 - 平均置信度|
  - Brier score：多分类均方概率误差 mean_i sum_c (p_ic - 1[y=c])^2
  - MCE：最大单箱 |经验准确率 - 平均置信度|
  - 温度缩放：验证折上拟合单温度 T，测试折 logits/T 后重算上述指标

温度由 prob 反推 logits = log(p + eps)，再除 T 重 softmax，无需留存原始 logits。
可靠性图：两前端分箱经验准确率 vs 置信度，叠加对角参考线，存 figs/reliability.png。

前置：先在本机跑 src/05_perturbation/robustness_snr_sweep.py 生成 npz。
用法（仓库根目录）：
    python src/06_metrics_figures/calibration_analysis.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT  # noqa: E402
import os, csv, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

PRED_DIR = os.path.join(OUT, "preds")
FIG_DIR = os.path.join(OUT, "figs")
os.makedirs(FIG_DIR, exist_ok=True)

FEATS = ["mel", "mfcc"]
N_FOLDS = 5
BINS = 10
EPS = 1e-12
FEAT_NICE = {"mel": "log-mel-CNN", "mfcc": "MFCC-CNN"}


def load_fold(feat, kind):
    labs, probs = [], []
    for k in range(1, N_FOLDS + 1):
        p = os.path.join(PRED_DIR, f"rob_{feat}_fold{k}_{kind}.npz")
        if not os.path.isfile(p):
            return None, None
        z = np.load(p)
        labs.append(z["lab"]); probs.append(z["prob"])
    return np.concatenate(labs), np.concatenate(probs)


def bin_stats(lab, prob, bins=BINS):
    conf = prob.max(1)
    correct = (prob.argmax(1) == lab).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    acc_b, conf_b, w_b = [], [], []
    for b in range(bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1])
        if m.sum() == 0:
            continue
        acc_b.append(float(correct[m].mean()))
        conf_b.append(float(conf[m].mean()))
        w_b.append(m.sum() / len(lab))
    return np.array(acc_b), np.array(conf_b), np.array(w_b)


def ece(lab, prob, bins=BINS):
    acc_b, conf_b, w_b = bin_stats(lab, prob, bins)
    return float((w_b * np.abs(acc_b - conf_b)).sum())


def mce(lab, prob, bins=BINS):
    acc_b, conf_b, _ = bin_stats(lab, prob, bins)
    return float(np.max(np.abs(acc_b - conf_b))) if len(acc_b) else float("nan")


def brier(lab, prob):
    k = prob.shape[1]
    onehot = np.eye(k)[lab]
    return float(np.mean(np.sum((prob - onehot) ** 2, axis=1)))


def fit_temperature(lab, prob):
    logits = np.log(prob + EPS)

    def nll(log_T):
        T = float(np.exp(log_T))
        z = logits / T
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        p = e / e.sum(1, keepdims=True)
        return float(-np.log(p[np.arange(len(lab)), lab] + EPS).mean())

    res = minimize_scalar(nll, bounds=(np.log(0.1), np.log(10.0)), method="bounded")
    return float(np.exp(res.x))


def apply_temperature(prob, T):
    logits = np.log(prob + EPS) / T
    logits = logits - logits.max(1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(1, keepdims=True)


def main():
    rows = []
    pooled = {}
    lines = ["R6 校准分析（五折 pooled，2000 条/前端；温度缩放在验证折拟合）", ""]

    for feat in FEATS:
        lab, prob = load_fold(feat, "clean")
        vlab, vprob = load_fold(feat, "val")
        if lab is None:
            lines.append(f"[{feat}] 缺少 R5 落盘 npz，请先跑 robustness_snr_sweep.py，跳过。")
            print(lines[-1])
            continue
        pooled[feat] = (lab, prob)

        T = fit_temperature(vlab, vprob)
        prob_t = apply_temperature(prob, T)

        row = dict(
            feat=feat, n=len(lab),
            ece=round(ece(lab, prob) * 100, 2),
            brier=round(brier(lab, prob), 4),
            mce=round(mce(lab, prob) * 100, 2),
            temperature=round(T, 3),
            ece_t=round(ece(lab, prob_t) * 100, 2),
            brier_t=round(brier(lab, prob_t), 4),
            mce_t=round(mce(lab, prob_t) * 100, 2),
        )
        rows.append(row)
        lines.append(f"== {FEAT_NICE[feat]} ==")
        lines.append(f"  未校准: ECE {row['ece']:.2f}%  Brier {row['brier']:.4f}  MCE {row['mce']:.2f}%")
        lines.append(f"  温度 T={row['temperature']:.3f} 后: ECE {row['ece_t']:.2f}%  "
                     f"Brier {row['brier_t']:.4f}  MCE {row['mce_t']:.2f}%")
        lines.append("")
        print(f"[{feat}] ECE {row['ece']:.2f} -> {row['ece_t']:.2f} (T={T:.3f}), "
              f"Brier {row['brier']:.4f} -> {row['brier_t']:.4f}")

    # 可靠性图（未校准，两前端对比）
    if pooled:
        fig, ax = plt.subplots(figsize=(5.2, 4.4))
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
        for feat, color in zip(FEATS, ["#1f77b4", "#d62728"]):
            if feat not in pooled:
                continue
            lab, prob = pooled[feat]
            acc_b, conf_b, _ = bin_stats(lab, prob)
            ax.plot(conf_b, acc_b, "-o", color=color, label=FEAT_NICE[feat])
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Empirical accuracy")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
        ax.set_title("Reliability diagram (10 bins, pooled 5 folds)")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "reliability.png"), dpi=300, facecolor="white")
        plt.close(fig)
        lines.append("可靠性图已存: results/figs/reliability.png")

    # 落盘 CSV
    csv_path = os.path.join(str(OUT), "calibration_summary.csv")
    fields = ["feat", "n", "ece", "brier", "mce", "temperature", "ece_t", "brier_t", "mce_t"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    lines.append("")
    lines.append("口径备注：ECE/MCE 为 10 分箱 pooled（五折合并）；Brier 为多分类均方概率误差；")
    lines.append("温度 T 在验证折（每折 20% 训练池）上以 NLL 拟合，测试折不参与温度选择。")

    txt_path = os.path.join(str(OUT), "calibration_stats.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print("汇总 CSV:", csv_path)
    print("汇总文本:", txt_path)


if __name__ == "__main__":
    main()
