# -*- coding: utf-8 -*-
"""
R2 补充 · 可学习线性投影（linproj-40）同组对照与配对检验。

把 linproj-40 放进 40 维线性压缩族，与现有基线按同一 (seed, fold) 配对：
  mel-40      手工先验线性投影（mel 滤波器组）  <- dimmatch_per_fold.csv
  pca-mel-40  无监督线性投影（PCA）            <- dimmatch_per_fold.csv
  mfcc-40     截断 DCT 线性投影               <- multiseed_per_fold.csv
  linproj-40  监督线性投影（1x1 卷积 128->40） <- learnproj_per_fold.csv

输出：
  1) results/learnproj_summary.csv   四前端 Acc / Macro-F1 / ECE / 训练时间 / 显存
  2) results/learnproj_stats.txt     对照表 + 配对差值、普通配对 t、NB 校正 t、
     Cohen's d、95% CI 与结论措辞

配对口径与 dimmatch_stats.py 一致：同一 (seed, fold)；差值为正表示后者更优；
NB 校正因子 1/(k·r)+n_test/n_train，k=5 折，r=3 种子，400/1280。

用法（仓库根目录，先跑完 learnproj_cnn.py）：
    python src/06_metrics_figures/learnproj_stats.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT  # noqa: E402
import os
import numpy as np
import pandas as pd
from scipy import stats

LEARNPROJ_CSV = os.path.join(str(OUT), "learnproj_per_fold.csv")
DIMMATCH_CSV = os.path.join(str(OUT), "dimmatch_per_fold.csv")
BASELINE_CSV = os.path.join(str(OUT), "multiseed_per_fold.csv")
BASELINE_SUMMARY = os.path.join(str(OUT), "summary.csv")
SUMMARY_CSV = os.path.join(str(OUT), "learnproj_summary.csv")
STATS_TXT = os.path.join(str(OUT), "learnproj_stats.txt")

K_FOLDS = 5
R_SEEDS = 3
N_TEST = 400
N_TRAIN = 1280
ALPHA = 0.05

METRICS = [("accuracy_pct", "Accuracy (%)"), ("macro_f1_pct", "Macro-F1 (%)")]

# 内部键 -> (显示名, 来源 CSV, 来源 feat 键, 维度, 表示)
GROUPS = {
    "mel40":     ("mel-40",     DIMMATCH_CSV,    "mel40",     40, "hand-crafted mel"),
    "pca_mel40": ("pca-mel-40",  DIMMATCH_CSV,    "pca_mel40", 40, "unsupervised PCA"),
    "mfcc40":    ("mfcc-40",     BASELINE_CSV,    "mfcc",      40, "truncated DCT"),
    "linproj40": ("linproj-40", LEARNPROJ_CSV,   "linproj40", 40, "learned linear map"),
}

# 配对对照：(前, 后, 说明)
PAIRS = [
    ("pca_mel40", "linproj40", "linproj-40 − pca-mel-40（监督可学习 vs 无监督 PCA）"),
    ("mel40", "linproj40", "linproj-40 − mel-40（可学习线性 vs 手工先验）"),
    ("mfcc40", "linproj40", "linproj-40 − mfcc-40（可学习线性 vs 截断 DCT）"),
]


def corrected_paired_t(d):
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
        winner = GROUPS[b if mean_d > 0 else a][0]
        lines.append(f"    校正 p<{ALPHA}：差异达显著（{winner} 更优）。")
    else:
        lines.append(f"    校正 p={p_corr:.4f} ≥ {ALPHA}：未达显著，写为趋势性差异，不宣称等价。")


def main():
    if not os.path.isfile(LEARNPROJ_CSV):
        raise SystemExit(f"找不到折级结果：{LEARNPROJ_CSV}，请先运行 learnproj_cnn.py")

    sources = {}
    for key, (_, csv_path, feat_key, _, _) in GROUPS.items():
        if os.path.isfile(csv_path):
            df = pd.read_csv(csv_path)
            sources[key] = df[df.feat == feat_key] if "feat" in df.columns else pd.DataFrame()
        else:
            sources[key] = pd.DataFrame()

    base_ece = {}
    if os.path.isfile(BASELINE_SUMMARY):
        bs = pd.read_csv(BASELINE_SUMMARY)
        base_ece = dict(zip(bs.pipeline, bs.ece_pct_10bins))

    rows = []
    table = {}
    for key, (name, _, _, dim, kind) in GROUPS.items():
        sub = sources[key]
        if not len(sub):
            continue
        if "ece_pct" in sub.columns:
            ece_mean = round(sub.ece_pct.mean(), 2)
            ece_kind = "foldmean"
        else:
            pipe = "mfcc_cnn" if key == "mfcc40" else None
            ece_mean = round(float(base_ece.get(pipe, float("nan"))), 2) if pipe else float("nan")
            ece_kind = "pooled"
        rows.append(dict(
            feat=key, label=name, dim=dim, kind=kind, n_runs=len(sub),
            acc_mean=round(sub.accuracy_pct.mean(), 2),
            acc_sd=round(sub.accuracy_pct.std(ddof=1), 2),
            f1_mean=round(sub.macro_f1_pct.mean(), 2),
            f1_sd=round(sub.macro_f1_pct.std(ddof=1), 2),
            ece_mean=ece_mean, ece_kind=ece_kind,
            train_min_mean=round(sub.train_min.mean(), 2),
            peak_mem_mb_mean=round(sub.peak_mem_mb.mean(), 1)))
        for metric, _ in METRICS:
            table[(key, metric)] = {(int(r.seed), int(r.fold)): float(getattr(r, metric))
                                    for r in sub.itertuples()}

    pd.DataFrame(rows).to_csv(SUMMARY_CSV, index=False, encoding="utf-8")

    lines = [f"R2 补充 · 40 维线性压缩族对照（{R_SEEDS} 种子 × {K_FOLDS} 折）", ""]
    lines.append(f"  {'前端':<14}{'维度':>5}{'Acc(%)':>13}{'F1(%)':>13}{'ECE(%)':>10}")
    for key, (name, _, _, dim, _) in GROUPS.items():
        sub = sources[key]
        if not len(sub):
            continue
        acc = f"{sub.accuracy_pct.mean():.1f}±{sub.accuracy_pct.std(ddof=1):.1f}"
        f1 = f"{sub.macro_f1_pct.mean():.1f}±{sub.macro_f1_pct.std(ddof=1):.1f}"
        if "ece_pct" in sub.columns:
            ece = f"{sub.ece_pct.mean():.2f}"
        else:
            ece = f"{base_ece.get('mfcc_cnn', float('nan')):.2f}*"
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
    lines.append("  · linproj-40 的 1x1 卷积是频带维线性组合，等价可学习 128x40 线性映射，"
                 "与 PCA/DCT/mel 同属线性族，不是新前端架构。")
    lines.append("  · 带 * 的 mfcc-40 ECE 为 pooled 口径，其余为折级均值，两类不可严格并列。")
    lines.append("  · 预期口径：若 linproj-40 落在 PCA 与 mel-40 之间或更低，结论写为"
                 "“同等线性族内，手工 mel 先验的价值无法被无监督 PCA 或可学习线性投影替代”；"
                 "不宣称可学习投影突破手工先验。")

    with open(STATS_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print("汇总表:", SUMMARY_CSV)
    print("检验结果:", STATS_TXT)


if __name__ == "__main__":
    main()
