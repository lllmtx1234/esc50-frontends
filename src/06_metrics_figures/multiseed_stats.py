# -*- coding: utf-8 -*-
"""
S1.3 / S1.4 多种子结果统计与配对检验。

读取 results/multiseed_per_fold.csv（multiseed_cnn.py 产出），输出：
  1) results/multiseed_summary.csv  每前端 Acc / Macro-F1 的均值±标准差
  2) results/multiseed_stats.txt     配对差值、普通配对 t、Nadeau–Bengio 校正 t、
     Cohen's d、95% 置信区间，以及结论措辞建议。

配对口径：同一 (seed, fold) 下 MFCC - mel；差值为正表示 MFCC 更优。
校正检验（Nadeau & Bengio, 2003；scikit-learn corrected paired t-test）：
    t = mean(d) / sqrt( (1/(k·r) + n_test/n_train) · var(d) )
  k=5 折，r=3 种子；ESC-50 每折测试 400 条、训练子集 1280 条。
  交叉验证折间训练集重叠会让普通配对 t 低估方差，校正因子予以补偿。

用法（仓库根目录）：
    python src/06_metrics_figures/multiseed_stats.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT  # noqa: E402
import os
import numpy as np
import pandas as pd
from scipy import stats

PER_FOLD_CSV = os.path.join(str(OUT), "multiseed_per_fold.csv")
SUMMARY_CSV = os.path.join(str(OUT), "multiseed_summary.csv")
STATS_TXT = os.path.join(str(OUT), "multiseed_stats.txt")

K_FOLDS = 5
R_SEEDS = 3
N_TEST = 400          # ESC-50 每折测试样本数
N_TRAIN = 1280        # 训练池 1600 × 0.8
ALPHA = 0.05

METRICS = [("accuracy_pct", "Accuracy (%)"), ("macro_f1_pct", "Macro-F1 (%)")]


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

    # 普通配对 t
    t_plain, p_plain = stats.ttest_rel(mfcc, mel)
    # 校正配对 t
    t_corr, p_corr, se_corr, factor = corrected_paired_t(d)
    # Cohen's d（配对，差值 SD）
    cohen_d = mean_d / sd_d if sd_d > 0 else float("nan")
    # 95% CI
    tcrit = stats.t.ppf(0.975, df=n - 1)
    se_plain = sd_d / np.sqrt(n)
    ci_plain = (mean_d - tcrit * se_plain, mean_d + tcrit * se_plain)
    ci_corr = (mean_d - tcrit * se_corr, mean_d + tcrit * se_corr)

    lines.append(f"【{label}】 配对数 n={n}（{R_SEEDS} 种子 × {K_FOLDS} 折）")
    lines.append(f"  配对差值 d = MFCC - mel：" + ", ".join(f"{x:+.2f}" for x in d))
    lines.append(f"  差值均值 {mean_d:+.2f}，差值 SD {sd_d:.2f}，Cohen's d {cohen_d:+.2f}")
    lines.append(f"  普通配对 t({n - 1}) = {t_plain:.3f}, p = {p_plain:.4f}")
    lines.append(f"  NB 校正 t({n - 1}) = {t_corr:.3f}, p = {p_corr:.4f}（校正因子 1/(k·r)+n_test/n_train = {factor:.3f}）")
    lines.append(f"  95% CI（普通）：[{ci_plain[0]:+.2f}, {ci_plain[1]:+.2f}]")
    lines.append(f"  95% CI（校正）：[{ci_corr[0]:+.2f}, {ci_corr[1]:+.2f}]")

    sig = p_corr < ALPHA
    direction = "MFCC 高于 mel" if mean_d > 0 else "mel 高于 MFCC"
    if sig:
        verdict = f"校正检验 p<{ALPHA}，差异达统计显著（{direction}），可按显著差异表述。"
    else:
        verdict = (f"校正检验 p={p_corr:.4f} ≥ {ALPHA}，差异未达统计显著；"
                   f"结论应写为“小样本下的趋势性差异（{direction}），未达统计显著”，不得写成 MFCC 明确更优。")
    lines.append(f"  结论：{verdict}")
    lines.append("")
    return dict(metric=metric, mean_d=mean_d, sd_d=sd_d, cohen_d=cohen_d,
                t_plain=t_plain, p_plain=p_plain, t_corr=t_corr, p_corr=p_corr,
                ci_plain=ci_plain, ci_corr=ci_corr, sig=sig, direction=direction)


def main():
    if not os.path.isfile(PER_FOLD_CSV):
        raise SystemExit(f"找不到折级结果：{PER_FOLD_CSV}，请先运行 multiseed_cnn.py")

    df = pd.read_csv(PER_FOLD_CSV)
    expected = K_FOLDS * R_SEEDS
    lines = ["多种子配对检验结果（MFCC - mel）", ""]

    # 汇总表：每前端均值±标准差
    rows = []
    for feat in ["mel", "mfcc"]:
        sub = df[df.feat == feat]
        rows.append(dict(
            feat=feat, n_seeds=R_SEEDS, n_folds=len(sub),
            acc_mean=round(sub.accuracy_pct.mean(), 2), acc_sd=round(sub.accuracy_pct.std(ddof=1), 2),
            f1_mean=round(sub.macro_f1_pct.mean(), 2), f1_sd=round(sub.macro_f1_pct.std(ddof=1), 2)))
    pd.DataFrame(rows).to_csv(SUMMARY_CSV, index=False, encoding="utf-8")

    if len(df) < expected * 2:
        lines.append(f"提示：当前仅 {len(df)} 折（预期 {expected * 2}），检验结果待全部种子跑完后再定稿。")
        lines.append("")

    # 配对透视
    piv = df.pivot_table(index=["seed", "fold"], columns="feat",
                         values=["accuracy_pct", "macro_f1_pct"])
    piv.columns = [f"{feat}_{metric}" for metric, feat in piv.columns]
    merged = piv.reset_index().dropna()

    results = []
    for metric, label in METRICS:
        results.append(analyze(merged, metric, label, lines))

    lines.append("口径备注：")
    lines.append("  · SD 为跨种子×折的样本标准差（ddof=1）；表注需写明多种子重复协议。")
    lines.append("  · NB 校正因子按 ESC-50 n_test=400、n_train=1280 计算；换数据集需更新这两个数。")
    lines.append("  · 校正检验自由度取 n-1；若审稿要求按折数自由度 k-1，需在论文补充材料中说明。")

    with open(STATS_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n".join(lines))
    print("汇总表:", SUMMARY_CSV)
    print("检验结果:", STATS_TXT)


if __name__ == "__main__":
    main()
