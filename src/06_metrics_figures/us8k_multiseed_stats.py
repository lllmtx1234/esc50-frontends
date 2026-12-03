# -*- coding: utf-8 -*-
"""
R4 补充 · US8K 多种子结果统计与配对检验。

读取 results/us8k_multiseed_per_fold.csv（us8k_multiseed_cnn.py 产出），输出：
  1) results/us8k_multiseed_summary.csv  每前端 Acc / Macro-F1 / ECE / 训练时间 / 峰值显存
  2) results/us8k_multiseed_stats.txt     配对差值、普通配对 t、Nadeau–Bengio 校正 t、
     Cohen's d、95% 置信区间，以及与 ESC-50 多种子复核的跨数据集对照提示。

配对口径：同一 (seed, fold) 下 MFCC - mel；差值为正表示 MFCC 更优。
NB 校正因子：1/(k·r) + n_test/n_train，k=10 折，r=3 种子；
US8K 每折测试约 873 条，训练池 9 折 × 0.8 约 6287 条（估算，若折大小不同按实际更新）。
跨数据集样本不可配对，对照表只比较方向与量级，不做跨数据集显著性检验。

用法（仓库根目录）：
    python src/06_metrics_figures/us8k_multiseed_stats.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT  # noqa: E402
import os
import numpy as np
import pandas as pd
from scipy import stats

PER_FOLD_CSV = os.path.join(str(OUT), "us8k_multiseed_per_fold.csv")
SUMMARY_CSV = os.path.join(str(OUT), "us8k_multiseed_summary.csv")
STATS_TXT = os.path.join(str(OUT), "us8k_multiseed_stats.txt")
ESC50_SUMMARY = os.path.join(str(OUT), "multiseed_summary.csv")

K_FOLDS = 10
R_SEEDS = 3
N_TEST = 873
N_TRAIN = 6287
ALPHA = 0.05

METRICS = [("accuracy_pct", "Accuracy (%)"),
           ("macro_f1_pct", "Macro-F1 (%)"),
           ("ece_pct", "ECE (%)（越低越好）")]


def corrected_paired_t(d):
    """Nadeau–Bengio 校正配对 t。返回 (t, p, se_corr, factor)。"""
    d = np.asarray(d, float)
    n = len(d)
    mean_d = d.mean()
    var_d = d.var(ddof=1)
    factor = 1.0 / (K_FOLDS * R_SEEDS) + N_TEST / N_TRAIN
    se_corr = np.sqrt(factor * var_d) if var_d > 0 else float("nan")
    t_corr = mean_d / se_corr if se_corr == se_corr and se_corr > 0 else float("nan")
    p_corr = 2 * stats.t.sf(abs(t_corr), df=n - 1) if t_corr == t_corr else float("nan")
    return t_corr, p_corr, se_corr, factor


def analyze(merged, metric, label, lines):
    mel = merged["mel_" + metric].to_numpy(float)
    mfcc = merged["mfcc_" + metric].to_numpy(float)
    d = mfcc - mel
    n = len(d)
    mean_d, sd_d = float(d.mean()), float(d.std(ddof=1))

    t_plain, p_plain = stats.ttest_rel(mfcc, mel)
    t_corr, p_corr, se_corr, factor = corrected_paired_t(d)
    cohen_d = mean_d / sd_d if sd_d > 0 else float("nan")
    tcrit = stats.t.ppf(0.975, df=n - 1)
    se_plain = sd_d / np.sqrt(n)
    ci_plain = (mean_d - tcrit * se_plain, mean_d + tcrit * se_plain)
    ci_corr = (mean_d - tcrit * se_corr, mean_d + tcrit * se_corr)

    lower_better = metric == "ece_pct"
    lines.append(f"【{label}】 配对数 n={n}（{R_SEEDS} 种子 × {K_FOLDS} 折）")
    lines.append(f"  配对差值 d = MFCC - mel：" + ", ".join(f"{x:+.2f}" for x in d))
    lines.append(f"  差值均值 {mean_d:+.2f}，差值 SD {sd_d:.2f}，Cohen's d {cohen_d:+.2f}")
    lines.append(f"  普通配对 t({n - 1}) = {t_plain:.3f}, p = {p_plain:.4f}")
    lines.append(f"  NB 校正 t({n - 1}) = {t_corr:.3f}, p = {p_corr:.4f}（校正因子 1/(k·r)+n_test/n_train = {factor:.3f}）")
    lines.append(f"  95% CI（普通）：[{ci_plain[0]:+.2f}, {ci_plain[1]:+.2f}]")
    lines.append(f"  95% CI（校正）：[{ci_corr[0]:+.2f}, {ci_corr[1]:+.2f}]")

    sig = p_corr < ALPHA
    if lower_better:
        direction = "MFCC 校准更好" if mean_d < 0 else "mel 校准更好"
    else:
        direction = "MFCC 高于 mel" if mean_d > 0 else "mel 高于 MFCC"
    if sig:
        verdict = f"校正检验 p<{ALPHA}，差异达统计显著（{direction}），可按显著差异表述。"
    else:
        verdict = (f"校正检验 p={p_corr:.4f} ≥ {ALPHA}，差异未达统计显著；"
                   f"结论写为“趋势性差异（{direction}），未达统计显著”。")
    lines.append(f"  结论：{verdict}")
    lines.append("")
    return dict(metric=metric, mean_d=mean_d, sd_d=sd_d, cohen_d=cohen_d,
                t_plain=t_plain, p_plain=p_plain, t_corr=t_corr, p_corr=p_corr,
                sig=sig, direction=direction)


def cross_dataset_block(lines):
    lines.append("跨数据集对照（ESC-50 为阶段 1 多种子复核口径；US8K 为本表多种子口径）")
    if not os.path.isfile(ESC50_SUMMARY):
        lines.append("  未找到 ESC-50 汇总 %s，跳过对照。" % ESC50_SUMMARY)
        lines.append("")
        return
    esc = pd.read_csv(ESC50_SUMMARY).set_index("feat")
    if not os.path.isfile(SUMMARY_CSV):
        lines.append("  US8K 汇总尚未生成，先列 ESC-50 基准。")
        lines.append("")
        return
    us = pd.read_csv(SUMMARY_CSV).set_index("feat")

    lines.append(f"  {'数据集':<10}{'前端':<10}{'Acc(%)':>10}{'F1(%)':>10}")
    for feat, tag in [("mel", "mel"), ("mfcc", "MFCC")]:
        e = esc.loc[feat]
        lines.append(f"  {'ESC-50':<10}{tag:<10}{e.acc_mean:>10.1f}{e.f1_mean:>10.1f}")
    for feat, tag in [("mel", "mel"), ("mfcc", "MFCC")]:
        if feat in us.index:
            u = us.loc[feat]
            lines.append(f"  {'US8K':<10}{tag:<10}{u.acc_mean:>10.1f}{u.f1_mean:>10.1f}")

    esc_gap = esc.loc["mfcc", "acc_mean"] - esc.loc["mel", "acc_mean"]
    if "mfcc" in us.index and "mel" in us.index:
        us_gap = us.loc["mfcc", "acc_mean"] - us.loc["mel", "acc_mean"]
        lines.append("")
        lines.append(f"  Acc 差距（MFCC - mel）：ESC-50 {esc_gap:+.1f} 点；US8K {us_gap:+.1f} 点。")
        same_dir = np.sign(esc_gap) == np.sign(us_gap)
        if same_dir:
            lines.append("  两数据集前端优劣方向一致：可写为“在两个数据集上趋势一致”，")
            lines.append("  但幅度与显著性需分别陈述，不合并成一个结论。")
        else:
            lines.append("  两数据集前端优劣方向不一致：写成边界讨论——前端排序依赖数据集，")
            lines.append("  不在论文里宣称某前端普适更优；差异原因留作局限与未来工作。")
    lines.append("")


def main():
    if not os.path.isfile(PER_FOLD_CSV):
        raise SystemExit(f"找不到折级结果：{PER_FOLD_CSV}，请先运行 us8k_multiseed_cnn.py")

    df = pd.read_csv(PER_FOLD_CSV)
    expected = K_FOLDS * R_SEEDS
    lines = ["US8K 多种子配对检验结果（MFCC - mel）", ""]

    rows = []
    for feat in ["mel", "mfcc"]:
        sub = df[df.feat == feat]
        rows.append(dict(
            feat=feat, n_seeds=R_SEEDS, n_folds=len(sub),
            acc_mean=round(sub.accuracy_pct.mean(), 2), acc_sd=round(sub.accuracy_pct.std(ddof=1), 2),
            f1_mean=round(sub.macro_f1_pct.mean(), 2), f1_sd=round(sub.macro_f1_pct.std(ddof=1), 2),
            ece_mean=round(sub.ece_pct.mean(), 2), ece_sd=round(sub.ece_pct.std(ddof=1), 2),
            train_min_mean=round(sub.train_min.mean(), 2),
            peak_mem_mb_mean=round(sub.peak_mem_mb.mean(), 1)))
    pd.DataFrame(rows).to_csv(SUMMARY_CSV, index=False, encoding="utf-8")

    if len(df) < expected * 2:
        lines.append(f"提示：当前仅 {len(df)} 折（预期 {expected * 2}），检验待全部种子跑完后定稿。")
        lines.append("")

    piv = df.pivot_table(index=["seed", "fold"], columns="feat",
                         values=["accuracy_pct", "macro_f1_pct", "ece_pct"])
    piv.columns = [f"{feat}_{metric}" for metric, feat in piv.columns]
    merged = piv.reset_index().dropna()

    for metric, label in METRICS:
        analyze(merged, metric, label, lines)

    cross_dataset_block(lines)

    lines.append("口径备注：")
    lines.append("  · SD 为跨种子×折的样本标准差（ddof=1）；表注需写明多种子重复协议（3 种子 × 10 折）。")
    lines.append("  · NB 校正因子按 US8K n_test≈873、n_train≈6287 估算；若折大小分布不同，按实际更新。")
    lines.append("  · 跨数据集样本不可配对，对照表只比较方向与量级，不做跨数据集显著性检验。")
    lines.append("  · ECE 为折级均值；与 ESC-50 pooled ECE 口径不同，跨数据集只看方向。")

    with open(STATS_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n".join(lines))
    print("汇总表:", SUMMARY_CSV)
    print("检验结果:", STATS_TXT)


if __name__ == "__main__":
    main()
