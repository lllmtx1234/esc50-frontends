# -*- coding: utf-8 -*-
"""
Stage 4 · 容量 × 维度扫描汇总。

把加宽模型 WideCNN 的折级结果，与现有 383k SmallCNN 的 40/128 结果按同一
多种子协议合并，判断“最优频带数是否随容量右移”：
  small mel-40  <- results/dimmatch_per_fold.csv  (feat=mel40)
  small mel-128 <- results/multiseed_per_fold.csv (feat=mel)
  wide  mel-40/128 <- results/capacity_per_fold.csv (model=wide)

输出：
  1) results/capacity_summary.csv   各容量×维度 Acc / Macro-F1 / ECE / 训练时间 / 显存
  2) results/capacity_stats.txt     对照表 + 同模型内 128−40 配对差值与 NB 校正 t

口径与 dimcurve_stats.py 一致：同一 (seed, fold) 配对；NB 校正因子
1/(k·r)+n_test/n_train，k=5 折、r=3 种子、400/1280。ECE 为折级均值；
缺折级 ECE 的基线留空，不用 pooled 值硬凑。

用法（仓库根目录，先跑完 capacity_sweep_cnn.py）：
    python src/07_stage3/capacity_stats.py
"""
import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT  # noqa: E402
import numpy as np
import pandas as pd
from scipy import stats

CAPACITY_CSV = os.path.join(str(OUT), "capacity_per_fold.csv")
DIMMATCH_CSV = os.path.join(str(OUT), "dimmatch_per_fold.csv")
MULTISEED_CSV = os.path.join(str(OUT), "multiseed_per_fold.csv")
SUMMARY_CSV = os.path.join(str(OUT), "capacity_summary.csv")
STATS_TXT = os.path.join(str(OUT), "capacity_stats.txt")

K_FOLDS = 5
R_SEEDS = 3
N_TEST = 400
N_TRAIN = 1280
ALPHA = 0.05
METRICS = [("accuracy_pct", "Accuracy (%)"), ("macro_f1_pct", "Macro-F1 (%)")]

# (model, feat, 来源 CSV, 来源内部 feat 键, 显示名)
GROUPS = [
    ("small", "mel40", DIMMATCH_CSV, "mel40", "small mel-40"),
    ("small", "mel128", MULTISEED_CSV, "mel", "small mel-128"),
    ("wide", "mel40", CAPACITY_CSV, "mel40", "wide mel-40"),
    ("wide", "mel128", CAPACITY_CSV, "mel128", "wide mel-128"),
]


def load_group(csv_path, feat_key):
    if not os.path.isfile(csv_path):
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    if "feat" not in df.columns:
        return pd.DataFrame()
    return df[df.feat == feat_key]


def corrected_paired_t(d):
    d = np.asarray(d, float)
    n = len(d)
    mean_d, var_d = d.mean(), d.var(ddof=1)
    factor = 1.0 / (K_FOLDS * R_SEEDS) + N_TEST / N_TRAIN
    se_corr = np.sqrt(factor * var_d) if var_d > 0 else float("nan")
    t_corr = mean_d / se_corr if se_corr == se_corr and se_corr > 0 else float("nan")
    p_corr = 2 * stats.t.sf(abs(t_corr), df=n - 1) if t_corr == t_corr else float("nan")
    return t_corr, p_corr, factor


def paired_compare(table, model, metric, lines):
    low = table.get((model, "mel40", metric))
    high = table.get((model, "mel128", metric))
    if not low or not high:
        lines.append(f"  [{model}] 40 或 128 缺折级结果，跳过配对。")
        return
    keys = sorted(set(low) & set(high))
    x = np.array([low[k] for k in keys], float)   # 40
    y = np.array([high[k] for k in keys], float)  # 128
    d = y - x
    n = len(d)
    if n < 2:
        lines.append(f"  [{model}] 配对数不足（n={n}），跳过检验。")
        return
    mean_d, sd_d = float(d.mean()), float(d.std(ddof=1))
    t_plain, p_plain = stats.ttest_rel(y, x)
    t_corr, p_corr, factor = corrected_paired_t(d)
    cohen_d = mean_d / sd_d if sd_d > 0 else float("nan")
    winner = "mel-128" if mean_d > 0 else "mel-40"
    sig = p_corr < ALPHA
    lines.append(f"  [{model}] mel-128 − mel-40（n={n}）")
    lines.append(f"    差值 {mean_d:+.2f}，差值 SD {sd_d:.2f}，Cohen's d {cohen_d:+.2f}；"
                 f"普通 t={t_plain:.3f}, p={p_plain:.4f}；"
                 f"NB 校正 t={t_corr:.3f}, p={p_corr:.4f}（因子 {factor:.3f}）")
    if sig:
        lines.append(f"    校正 p<{ALPHA}：{winner} 显著更优。")
    else:
        lines.append(f"    校正 p={p_corr:.4f} ≥ {ALPHA}：未达显著，写为趋势性差异，不宣称等价；"
                     f"均值偏向 {winner}。")


def main():
    rows = []
    table = {}
    groups = {}
    for model, feat, csv_path, feat_key, name in GROUPS:
        sub = load_group(csv_path, feat_key)
        groups[(model, feat)] = sub
        if not len(sub):
            continue
        ece_mean = round(sub.ece_pct.mean(), 2) if "ece_pct" in sub.columns else float("nan")
        rows.append(dict(
            model=model, feat=feat, label=name, n_runs=len(sub),
            acc_mean=round(sub.accuracy_pct.mean(), 2),
            acc_sd=round(sub.accuracy_pct.std(ddof=1), 2),
            f1_mean=round(sub.macro_f1_pct.mean(), 2),
            f1_sd=round(sub.macro_f1_pct.std(ddof=1), 2),
            ece_mean=ece_mean,
            train_min_mean=round(sub.train_min.mean(), 2),
            peak_mem_mb_mean=round(sub.peak_mem_mb.mean(), 1)))
        for metric, _ in METRICS:
            table[(model, feat, metric)] = {
                (int(r.seed), int(r.fold)): float(getattr(r, metric)) for r in sub.itertuples()}

    pd.DataFrame(rows).to_csv(SUMMARY_CSV, index=False, encoding="utf-8")

    lines = [f"Stage 4 · 容量 × 维度扫描（{R_SEEDS} 种子 × {K_FOLDS} 折）", ""]
    lines.append(f"  {'配置':>16}{'Acc(%)':>15}{'F1(%)':>15}{'ECE(%)':>10}{'min/折':>10}{'MB':>9}")
    for r in rows:
        ece_str = f"{r['ece_mean']:.2f}" if not np.isnan(r['ece_mean']) else "—"
        lines.append(f"  {r['label']:>16}{r['acc_mean']:>7.1f}±{r['acc_sd']:<5.1f}"
                     f"{r['f1_mean']:>7.1f}±{r['f1_sd']:<5.1f}{ece_str:>10}"
                     f"{r['train_min_mean']:>10.2f}{r['peak_mem_mb_mean']:>9.1f}")
    lines.append("")

    # 各模型内部 128 − 40 配对
    for metric, label in METRICS:
        lines.append(f"【{label}】同模型内 mel-128 − mel-40 配对差值")
        for model in ["small", "wide"]:
            paired_compare(table, model, metric, lines)
        lines.append("")

    # 最优维度随容量是否右移：只做描述性提示，不预设结论
    lines.append("口径备注：")
    lines.append(f"  · 配对数 n={R_SEEDS}×{K_FOLDS}={R_SEEDS*K_FOLDS}；SD 为跨种子×折样本标准差（ddof=1）。")
    lines.append(f"  · NB 校正因子 1/(k·r)+n_test/n_train = 1/({K_FOLDS}×{R_SEEDS})+{N_TEST}/{N_TRAIN}。")
    lines.append("  · small 与 wide 同一 STFT、同一训练预算，仅通道宽度不同；特征目录一致。")
    lines.append("  · 校正后不显著只写趋势，非显著≠等价；是否右移以两组最优维度的均值差与显著性为准。")
    lines.append("  · 若 wide 的最优维度仍是 mel-40，结论写“容量未改变最优维度”，不预设标度律成立。")

    with open(STATS_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print("汇总表:", SUMMARY_CSV)
    print("检验结果:", STATS_TXT)


if __name__ == "__main__":
    main()
