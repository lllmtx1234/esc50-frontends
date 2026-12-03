# -*- coding: utf-8 -*-
"""
Stage 2 · Holm step-down 多重比较校正（在 Nadeau–Bengio 校正 p 之上）。

族定义（用户拍板）：5 组定向配对 × 2 指标（Accuracy, Macro-F1）= 10 个检验。
先对每个配对在折级数据上复现 NB 校正配对 t 的 p（口径与 dimmatch_stats.py 一致），
再对这 10 个 NB 校正 p 做 Holm-Bonferroni step-down，输出调整后 p 与 0.05 显著性判定。

口径备注：
  · NB 校正是修正重采样乐观偏差的方差校正；Holm 是控制族系错误率（FWER），
    两者作用不同，可叠加。这里 Holm 的输入是 NB 校正 p。
  · n=15（3 种子 × 5 折）；非显著 ≠ 等价。

用法（仓库根目录）：
    python src/06_metrics_figures/holm_correction.py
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
HOLM_CSV = os.path.join(str(OUT), "dimmatch_holm.csv")
HOLM_TXT = os.path.join(str(OUT), "dimmatch_holm.txt")

K_FOLDS = 5
R_SEEDS = 3
N_TEST = 400
N_TRAIN = 1280
ALPHA = 0.05

METRICS = [("accuracy_pct", "Accuracy"), ("macro_f1_pct", "Macro-F1")]

NEW_FEATS = {
    "mel40": "mel-40",
    "dct128": "dct-128",
    "pca_mel40": "pca-mel-40",
}
BASELINE = {
    "mel128": ("mel", "mel-128"),
    "mfcc40": ("mfcc", "mfcc-40"),
}

# 配对：(前, 后, 说明)
PAIRS = [
    ("mel128", "dct128", "dct-128 − mel-128"),
    ("mfcc40", "mel40", "mel-40 − mfcc-40"),
    ("mfcc40", "pca_mel40", "pca-mel-40 − mfcc-40"),
    ("mel40", "pca_mel40", "pca-mel-40 − mel-40"),
    ("mel128", "mel40", "mel-40 − mel-128"),
]


def holm_adjust(pvals):
    """Holm-Bonferroni step-down 调整后 p（单调累积最大，截到 1）。返回与输入等长数组。"""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj_sorted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):  # rank 0-based
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj_sorted[rank] = min(1.0, running)
    adj = np.empty(m)
    for rank, idx in enumerate(order):
        adj[idx] = adj_sorted[rank]
    return adj


def corrected_paired_t(d):
    d = np.asarray(d, float)
    n = len(d)
    mean_d, var_d = d.mean(), d.var(ddof=1)
    factor = 1.0 / (K_FOLDS * R_SEEDS) + N_TEST / N_TRAIN
    se_corr = np.sqrt(factor * var_d) if var_d > 0 else float("nan")
    t_corr = mean_d / se_corr if se_corr == se_corr and se_corr > 0 else float("nan")
    p_corr = 2 * stats.t.sf(abs(t_corr), df=n - 1) if t_corr == t_corr else float("nan")
    return t_corr, p_corr, factor


def main():
    new_df = pd.read_csv(PER_FOLD_CSV)
    base_df = pd.read_csv(BASELINE_CSV)

    table = {}
    for feat in NEW_FEATS:
        sub = new_df[new_df.feat == feat]
        for metric, _ in METRICS:
            table[(feat, metric)] = {(int(r.seed), int(r.fold)): float(getattr(r, metric))
                                     for r in sub.itertuples()}
    for bkey, (bfeat, _) in BASELINE.items():
        sub = base_df[base_df.feat == bfeat]
        for metric, _ in METRICS:
            table[(bkey, metric)] = {(int(r.seed), int(r.fold)): float(getattr(r, metric))
                                     for r in sub.itertuples()}

    records = []
    for metric, mlabel in METRICS:
        for a, b, plabel in PAIRS:
            va, vb = table[(a, metric)], table[(b, metric)]
            keys = sorted(set(va) & set(vb))
            x = np.array([va[k] for k in keys], float)
            y = np.array([vb[k] for k in keys], float)
            d = y - x
            t_corr, p_nb, factor = corrected_paired_t(d)
            records.append(dict(
                metric=mlabel, pair=plabel, n=len(d),
                mean_diff=round(float(d.mean()), 2),
                cohen_d=round(float(d.mean() / d.std(ddof=1)), 2) if d.std(ddof=1) > 0 else float("nan"),
                p_nb=round(float(p_nb), 4),
            ))

    df = pd.DataFrame(records)
    df["p_holm"] = np.round(holm_adjust(df["p_nb"].values), 4)
    df["reject_holm"] = df["p_holm"] < ALPHA
    df = df.sort_values(["metric", "p_holm"]).reset_index(drop=True)
    df.to_csv(HOLM_CSV, index=False, encoding="utf-8")

    lines = ["Stage 2 · Holm step-down 校正（族 = 5 配对 × 2 指标 = 10 检验, α=0.05）", ""]
    lines.append(f"  NB 校正因子 1/(k·r)+n_test/n_train = 1/({K_FOLDS}×{R_SEEDS})+{N_TEST}/{N_TRAIN}；"
                 "Holm 输入为 NB 校正 p。")
    lines.append("")
    for metric, mlabel in METRICS:
        sub = df[df.metric == mlabel]
        lines.append(f"【{mlabel}】")
        for r in sub.itertuples():
            flag = "显著" if r.reject_holm else "趋势/不显著"
            lines.append(f"  {r.pair:<26} Δ {r.mean_diff:+.2f} (d {r.cohen_d:+.2f})  "
                         f"p_NB={r.p_nb:.4f}  p_Holm={r.p_holm:.4f}  [{flag}]")
        lines.append("")

    # 敏感性对照：按指标分两族（各 5 检验）分别 Holm
    lines.append("敏感性对照（按指标分两族，各 5 检验）：")
    for metric, mlabel in METRICS:
        sub = df[df.metric == mlabel].reset_index(drop=True)
        adj = holm_adjust(sub["p_nb"].values)
        for i, r in sub.iterrows():
            lines.append(f"  {mlabel:<11} {r.pair:<26} p_NB={r.p_nb:.4f}  p_Holm(族5)={adj[i]:.4f}")
    lines.append("")
    lines.append("口径备注：非显著 ≠ 等价；n=15，小样本下仅达 Holm 显著才宣称组间差异。")

    with open(HOLM_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print("结果表:", HOLM_CSV)
    print("结果文本:", HOLM_TXT)


if __name__ == "__main__":
    main()
