# -*- coding: utf-8 -*-
"""
Stage 3 · log-mel 维度-性能曲线汇总。

把同一多种子协议（seeds 42/1/2 × 官方五折）下不同 n_mels 的结果合并成一条
维度-性能曲线：
  mel-40  <- results/dimmatch_per_fold.csv   (feat=mel40)
  mel-64/80/96 <- results/dimcurve_per_fold.csv (feat=mel64/80/96)
  mel-128 <- results/multiseed_per_fold.csv  (feat=mel)

输出：
  1) results/dimcurve_summary.csv   各维度 Acc / Macro-F1 / ECE / 训练时间 / 显存
  2) results/dimcurve_stats.txt    按维度排序的对照表 + 相邻维度配对差值与 NB 校正 t

口径与 dimmatch_stats.py 一致：同一 (seed, fold) 配对；NB 校正因子
1/(k·r)+n_test/n_train，k=5 折、r=3 种子、400/1280。ECE 为折级均值。

用法（仓库根目录）：
    python src/07_stage3/dimcurve_stats.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT  # noqa: E402
import os
import numpy as np
import pandas as pd
from scipy import stats

DIMCURVE_CSV = os.path.join(str(OUT), "dimcurve_per_fold.csv")
DIMMATCH_CSV = os.path.join(str(OUT), "dimmatch_per_fold.csv")
MULTISEED_CSV = os.path.join(str(OUT), "multiseed_per_fold.csv")
SUMMARY_OLD_CSV = os.path.join(str(OUT), "summary.csv")
SUMMARY_CSV = os.path.join(str(OUT), "dimcurve_summary.csv")
STATS_TXT = os.path.join(str(OUT), "dimcurve_stats.txt")

K_FOLDS = 5
R_SEEDS = 3
N_TEST = 400
N_TRAIN = 1280
ALPHA = 0.05
METRICS = [("accuracy_pct", "Accuracy (%)"), ("macro_f1_pct", "Macro-F1 (%)")]

# 曲线顺序：维度 -> (来源 CSV, 内部 feat 键, 显示名, summary.csv pipeline 或 None)
CURVE = [
    (40, DIMMATCH_CSV, "mel40", "mel-40", None),
    (64, DIMCURVE_CSV, "mel64", "mel-64", None),
    (80, DIMCURVE_CSV, "mel80", "mel-80", None),
    (96, DIMCURVE_CSV, "mel96", "mel-96", None),
    (128, MULTISEED_CSV, "mel", "mel-128", "mel_cnn"),
]


def load_source():
    """返回 {dim: DataFrame 子集}，缺文件/缺键时对应维度留空。"""
    by_dim = {}
    for dim, csv, feat, name, _ in CURVE:
        if not os.path.isfile(csv):
            by_dim[dim] = pd.DataFrame()
            continue
        df = pd.read_csv(csv)
        sub = df[df.feat == feat] if "feat" in df.columns else pd.DataFrame()
        by_dim[dim] = sub
    return by_dim


def load_pooled_ece():
    """summary.csv 的 pooled ECE（pipeline -> ece_pct_10bins），折级缺 ECE 时回退。"""
    if not os.path.isfile(SUMMARY_OLD_CSV):
        return {}
    df = pd.read_csv(SUMMARY_OLD_CSV)
    return dict(zip(df.pipeline, df.ece_pct_10bins))


def corrected_paired_t(d):
    d = np.asarray(d, float)
    n = len(d)
    mean_d, var_d = d.mean(), d.var(ddof=1)
    factor = 1.0 / (K_FOLDS * R_SEEDS) + N_TEST / N_TRAIN
    se_corr = np.sqrt(factor * var_d) if var_d > 0 else float("nan")
    t_corr = mean_d / se_corr if se_corr == se_corr and se_corr > 0 else float("nan")
    p_corr = 2 * stats.t.sf(abs(t_corr), df=n - 1) if t_corr == t_corr else float("nan")
    return t_corr, p_corr, factor


def analyze(table, dim_a, dim_b, metric, lines, label):
    va, vb = table[(dim_a, metric)], table[(dim_b, metric)]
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
    lines.append(f"  {label}（n={n}）")
    lines.append(f"    差值 {mean_d:+.2f}，差值 SD {sd_d:.2f}，Cohen's d {cohen_d:+.2f}；"
                 f"普通 t={t_plain:.3f}, p={p_plain:.4f}；"
                 f"NB 校正 t={t_corr:.3f}, p={p_corr:.4f}（因子 {factor:.3f}）")
    if p_corr < ALPHA:
        winner = f"mel-{dim_b if mean_d > 0 else dim_a}"
        lines.append(f"    校正 p<{ALPHA}：差异达显著（{winner} 更优）。")
    else:
        lines.append(f"    校正 p={p_corr:.4f} ≥ {ALPHA}：未达显著，写为趋势性差异，不宣称等价。")


def main():
    by_dim = load_source()
    pooled_ece = load_pooled_ece()
    rows = []
    table = {}
    lines = [f"Stage 3 · log-mel 维度-性能曲线（{R_SEEDS} 种子 × {K_FOLDS} 折）", ""]

    for dim, _, _, name, pipe in CURVE:
        sub = by_dim[dim]
        if not len(sub):
            lines.append(f"  {name}: 缺折级结果，跳过（先跑对应训练脚本）。")
            continue
        # ECE：折级 CSV 有 ece_pct 用折级均值；否则回退 summary.csv 的 pooled ECE（标 *）
        if "ece_pct" in sub.columns:
            ece_mean = round(sub.ece_pct.mean(), 2)
            ece_kind = "foldmean"
        else:
            ece_mean = round(float(pooled_ece.get(pipe, float("nan"))), 2) if pipe else float("nan")
            ece_kind = "pooled"
        rows.append(dict(
            dim=dim, feat=name, n_runs=len(sub),
            acc_mean=round(sub.accuracy_pct.mean(), 2),
            acc_sd=round(sub.accuracy_pct.std(ddof=1), 2),
            f1_mean=round(sub.macro_f1_pct.mean(), 2),
            f1_sd=round(sub.macro_f1_pct.std(ddof=1), 2),
            ece_mean=ece_mean, ece_kind=ece_kind,
            train_min_mean=round(sub.train_min.mean(), 2),
            peak_mem_mb_mean=round(sub.peak_mem_mb.mean(), 1)))
        for metric, _ in METRICS:
            table[(dim, metric)] = {(int(r.seed), int(r.fold)): float(getattr(r, metric))
                                    for r in sub.itertuples()}

    pd.DataFrame(rows).to_csv(SUMMARY_CSV, index=False, encoding="utf-8")

    # 对照表
    lines.append(f"  {'维度':>6}{'Acc(%)':>14}{'F1(%)':>14}{'ECE(%)':>10}{'min/折':>10}{'MB':>9}")
    for r in rows:
        ece_str = f"{r['ece_mean']:.2f}*" if r["ece_kind"] == "pooled" else f"{r['ece_mean']:.2f}"
        lines.append(f"  {r['dim']:>6}{r['acc_mean']:>7.1f}±{r['acc_sd']:<5.1f}"
                     f"{r['f1_mean']:>7.1f}±{r['f1_sd']:<5.1f}{ece_str:>10}"
                     f"{r['train_min_mean']:>10.2f}{r['peak_mem_mb_mean']:>9.1f}")
    lines.append("")

    # 相邻维度配对
    dims_present = [d for d, _, _, _, _ in CURVE if len(by_dim[d])]
    for metric, label in METRICS:
        lines.append(f"【{label}】相邻维度配对差值（高维 − 低维）")
        for a, b in zip(dims_present[:-1], dims_present[1:]):
            analyze(table, a, b, metric, lines, f"mel-{b} − mel-{a}")
        lines.append("")

    lines.append("口径备注：")
    lines.append(f"  · 配对数 n={R_SEEDS}×{K_FOLDS}={R_SEEDS*K_FOLDS}；SD 为跨种子×折样本标准差（ddof=1）。")
    lines.append(f"  · NB 校正因子 1/(k·r)+n_test/n_train = 1/({K_FOLDS}×{R_SEEDS})+{N_TEST}/{N_TRAIN}。")
    lines.append("  · 所有维度同一 STFT、同一 SmallCNN、同一训练预算；仅 n_mels 不同。")
    lines.append("  · 校正后不显著只写趋势，非显著≠等价；ECE 为折级均值。")
    lines.append("  · 带 * 的 mel-128 ECE 为 summary.csv 的 pooled 口径，与折级均值不可严格并列。")

    with open(STATS_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print("汇总表:", SUMMARY_CSV)
    print("检验结果:", STATS_TXT)


if __name__ == "__main__":
    main()
