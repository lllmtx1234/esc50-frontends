# -*- coding: utf-8 -*-
"""
R2 维度匹配 · 多种子五折汇总、同维对照与配对检验。

读取 results/dimmatch_per_fold.csv（三新前端，dimmatch_cnn.py 产出，seeds 42/1/2），
基线 mel-128 / mfcc-40 取自 results/multiseed_per_fold.csv（同一多种子协议），
按 (seed, fold) 配对。输出：
  1) results/dimmatch_summary.csv   三新前端 Acc / Macro-F1 / ECE / 训练时间 / 显存
  2) results/dimmatch_stats.txt     五前端对照表、同维/跨维配对差值、普通配对 t、
     Nadeau–Bengio 校正 t、Cohen's d、95% CI 与结论措辞

对照结构（同一 STFT、同一 SmallCNN、同一训练预算）：
  128 维：mel-128（基线 mel） vs dct-128（新）
   40 维：mfcc-40（基线 mfcc） vs mel-40（新） vs pca-mel-40（新）
  同表示跨维：mel-128 vs mel-40

配对口径：同一 (seed, fold) 下比较；差值为正表示后者更优。
NB 校正因子：1/(k·r) + n_test/n_train，k=5 折，r=3 种子；ESC-50 每折测试 400 条，
训练池 4 折 × 0.8 ≈ 1280 条。基线 ECE 为 pooled 口径，新前端 ECE 为折级均值，不可并列。

用法（仓库根目录）：
    python src/06_metrics_figures/dimmatch_stats.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT  # noqa: E402
import os
import numpy as np
import pandas as pd
from scipy import stats

PER_FOLD_CSV = os.path.join(str(OUT), "dimmatch_per_fold.csv")
BASELINE_CSV = os.path.join(str(OUT), "multiseed_per_fold.csv")
BASELINE_SUMMARY = os.path.join(str(OUT), "summary.csv")
SUMMARY_CSV = os.path.join(str(OUT), "dimmatch_summary.csv")
STATS_TXT = os.path.join(str(OUT), "dimmatch_stats.txt")

K_FOLDS = 5
R_SEEDS = 3
N_TEST = 400
N_TRAIN = 1280
ALPHA = 0.05

METRICS = [("accuracy_pct", "Accuracy (%)"), ("macro_f1_pct", "Macro-F1 (%)")]

# 新前端内部键 -> (显示名, 维度, 表示)
NEW_FEATS = {
    "mel40": ("mel-40", 40, "log-mel"),
    "dct128": ("dct-128", 128, "full DCT"),
    "pca_mel40": ("pca-mel-40", 40, "PCA of mel-128"),
}
# 基线内部键 -> (multiseed CSV feat, 显示名, 维度, 表示)
BASELINE = {
    "mel128": ("mel", "mel-128", 128, "log-mel"),
    "mfcc40": ("mfcc", "mfcc-40", 40, "truncated DCT"),
}

# 配对对照：(前, 后, 说明)
PAIRS = [
    ("mel128", "dct128", "128 维：dct-128 − mel-128（表示类型效应）"),
    ("mfcc40", "mel40", "40 维：mel-40 − mfcc-40（表示类型效应）"),
    ("mfcc40", "pca_mel40", "40 维：pca-mel-40 − mfcc-40（压缩方式效应）"),
    ("mel40", "pca_mel40", "40 维：pca-mel-40 − mel-40（压缩方式效应）"),
    ("mel128", "mel40", "同表示：mel-40 − mel-128（维度效应）"),
]


def disp(key):
    if key in NEW_FEATS:
        return NEW_FEATS[key][0]
    if key in BASELINE:
        return BASELINE[key][1]
    return key


def corrected_paired_t(d):
    """Nadeau–Bengio 校正配对 t。返回 (t, p, factor)。"""
    d = np.asarray(d, float)
    n = len(d)
    mean_d, var_d = d.mean(), d.var(ddof=1)
    factor = 1.0 / (K_FOLDS * R_SEEDS) + N_TEST / N_TRAIN
    se_corr = np.sqrt(factor * var_d) if var_d > 0 else float("nan")
    t_corr = mean_d / se_corr if se_corr == se_corr and se_corr > 0 else float("nan")
    p_corr = 2 * stats.t.sf(abs(t_corr), df=n - 1) if t_corr == t_corr else float("nan")
    return t_corr, p_corr, factor


def analyze(table, a, b, metric, lines, label):
    va, vb = table[(a, metric)], table[(b, metric)]
    keys = sorted(set(va) & set(vb))
    x = np.array([va[k] for k in keys], float)
    y = np.array([vb[k] for k in keys], float)
    d = y - x
    n = len(d)
    if n < 2:
        lines.append(f"  {label}: 配对数不足（n={n}），跳过检验。")
        return
    mean_d, sd_d = float(d.mean()), float(d.std(ddof=1))
    t_plain, p_plain = stats.ttest_rel(y, x)
    t_corr, p_corr, factor = corrected_paired_t(d)
    cohen_d = mean_d / sd_d if sd_d > 0 else float("nan")
    tcrit = stats.t.ppf(0.975, df=n - 1)
    se_plain = sd_d / np.sqrt(n)
    ci_plain = (mean_d - tcrit * se_plain, mean_d + tcrit * se_plain)
    lines.append(f"  {label}（n={n}）")
    lines.append(f"    差值 {mean_d:+.2f}，差值 SD {sd_d:.2f}，Cohen's d {cohen_d:+.2f}；"
                 f"普通 t({n-1})={t_plain:.3f}, p={p_plain:.4f}；"
                 f"NB 校正 t({n-1})={t_corr:.3f}, p={p_corr:.4f}（因子 {factor:.3f}）")
    lines.append(f"    95% CI（普通）[{ci_plain[0]:+.2f}, {ci_plain[1]:+.2f}]")
    if p_corr < ALPHA:
        winner = disp(b if mean_d > 0 else a)
        lines.append(f"    校正 p<{ALPHA}：差异达显著（{winner} 更优）。")
    else:
        lines.append(f"    校正 p={p_corr:.4f} ≥ {ALPHA}：未达显著，写为趋势性差异，不宣称等价。")


def main():
    if not os.path.isfile(PER_FOLD_CSV):
        raise SystemExit(f"找不到折级结果：{PER_FOLD_CSV}，请先运行 dimmatch_cnn.py")
    new_df = pd.read_csv(PER_FOLD_CSV)
    base_df = pd.read_csv(BASELINE_CSV) if os.path.isfile(BASELINE_CSV) else pd.DataFrame()
    base_ece = {}
    if os.path.isfile(BASELINE_SUMMARY):
        bs = pd.read_csv(BASELINE_SUMMARY)
        base_ece = dict(zip(bs.pipeline, bs.ece_pct_10bins))

    # 汇总：三新前端（跨种子×折）
    rows = []
    for feat in NEW_FEATS:
        sub = new_df[new_df.feat == feat]
        if not len(sub):
            continue
        rows.append(dict(
            feat=feat, n_seeds=sub.seed.nunique(), n_runs=len(sub),
            acc_mean=round(sub.accuracy_pct.mean(), 2), acc_sd=round(sub.accuracy_pct.std(ddof=1), 2),
            f1_mean=round(sub.macro_f1_pct.mean(), 2), f1_sd=round(sub.macro_f1_pct.std(ddof=1), 2),
            ece_mean=round(sub.ece_pct.mean(), 2), ece_sd=round(sub.ece_pct.std(ddof=1), 2),
            train_min_mean=round(sub.train_min.mean(), 2),
            peak_mem_mb_mean=round(sub.peak_mem_mb.mean(), 1)))
    pd.DataFrame(rows).to_csv(SUMMARY_CSV, index=False, encoding="utf-8")

    # 配对表：键 (seed, fold)
    table = {}
    for feat in NEW_FEATS:
        sub = new_df[new_df.feat == feat]
        for metric, _ in METRICS:
            table[(feat, metric)] = {(int(r.seed), int(r.fold)): float(getattr(r, metric))
                                     for r in sub.itertuples()}
    for bkey, (bfeat, _, _, _) in BASELINE.items():
        sub = base_df[base_df.feat == bfeat]
        for metric, _ in METRICS:
            table[(bkey, metric)] = {(int(r.seed), int(r.fold)): float(getattr(r, metric))
                                     for r in sub.itertuples()}

    lines = [f"R2 维度匹配多种子对照（{R_SEEDS} 种子 × {K_FOLDS} 折）", ""]

    # 五前端对照表
    lines.append(f"  {'前端':<14}{'维度':>5}{'Acc(%)':>13}{'F1(%)':>13}{'ECE(%)':>10}")
    order = [("mel128", "base"), ("dct128", "new"), ("mel40", "new"),
             ("mfcc40", "base"), ("pca_mel40", "new")]
    for key, kind in order:
        if kind == "base":
            bfeat, name, dim, _ = BASELINE[key]
            sub = base_df[base_df.feat == bfeat]
            if not len(sub):
                continue
            acc = f"{sub.accuracy_pct.mean():.1f}±{sub.accuracy_pct.std(ddof=1):.1f}"
            f1 = f"{sub.macro_f1_pct.mean():.1f}±{sub.macro_f1_pct.std(ddof=1):.1f}"
            pipe = "mel_cnn" if bfeat == "mel" else "mfcc_cnn"
            ece = f"{base_ece.get(pipe, float('nan')):.2f}*"
        else:
            name, dim, _ = NEW_FEATS[key]
            sub = new_df[new_df.feat == key]
            if not len(sub):
                continue
            acc = f"{sub.accuracy_pct.mean():.1f}±{sub.accuracy_pct.std(ddof=1):.1f}"
            f1 = f"{sub.macro_f1_pct.mean():.1f}±{sub.macro_f1_pct.std(ddof=1):.1f}"
            ece = f"{sub.ece_pct.mean():.2f}"
        lines.append(f"  {name:<14}{dim:>5}{acc:>13}{f1:>13}{ece:>10}")
    lines.append("")

    for metric, label in METRICS:
        lines.append(f"【{label}】配对差值（后 − 前）")
        for a, b, plabel in PAIRS:
            analyze(table, a, b, metric, lines, plabel)
        lines.append("")

    lines.append("口径备注：")
    lines.append(f"  · 配对数 n={R_SEEDS}×{K_FOLDS}={R_SEEDS*K_FOLDS}；SD 为跨种子×折样本标准差（ddof=1）。")
    lines.append(f"  · NB 校正因子 1/(k·r)+n_test/n_train = 1/({K_FOLDS}×{R_SEEDS})+{N_TEST}/{N_TRAIN}；"
                 "校正后仍不显著只写趋势，非显著≠等价。")
    lines.append("  · 带 * 的基线 ECE 为 pooled 口径，新前端 ECE 为折级均值，两类不可严格并列。")
    lines.append("  · PCA 仅在每折训练子集帧上拟合，验证/测试复用训练集 PCA；DCT-128 与 mfcc-40 同属一个 DCT 家族。")

    with open(STATS_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print("汇总表:", SUMMARY_CSV)
    print("检验结果:", STATS_TXT)


if __name__ == "__main__":
    main()
