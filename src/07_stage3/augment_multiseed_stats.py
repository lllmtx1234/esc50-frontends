# -*- coding: utf-8 -*-
"""
Stage 3 · 增强对照多种子统计（specaug / mixup / mixup_specaug × mel / mfcc）。

读取 results/augment_multiseed_per_fold.csv（augment_multiseed_cnn.py 产出，
seeds 42/1/2 × 五折），clean 基线取 results/multiseed_per_fold.csv（无增强、
同一多种子协议）。按 (seed, fold) 配对，输出：
  1) results/augment_multiseed_summary.csv  每条件×前端 Acc/F1/ECE 及相对 clean 差值
  2) results/augment_multiseed_stats.txt     对照表、增强−clean 配对差值与 NB 校正 t、
     前端差距（MFCC−mel）在增强前后的方向变化

口径与 multiseed_stats.py / augment_stats.py 一致：
  · Acc/F1 为折级均值 ± 样本标准差（ddof=1）；ECE 为折级均值。
  · NB 校正因子 1/(k·r)+n_test/n_train，k=5、r=3、400/1280。
  · 增强只作用于训练集；验证/测试集与 clean 完全一致。
  · 校正后不显著只写趋势，非显著≠等价。

用法（仓库根目录）：
    python src/07_stage3/augment_multiseed_stats.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT  # noqa: E402
import os
import numpy as np
import pandas as pd
from scipy import stats

AUG_CSV = os.path.join(str(OUT), "augment_multiseed_per_fold.csv")
CLEAN_CSV = os.path.join(str(OUT), "multiseed_per_fold.csv")
SUMMARY_OLD_CSV = os.path.join(str(OUT), "summary.csv")
SUMMARY_CSV = os.path.join(str(OUT), "augment_multiseed_summary.csv")
STATS_TXT = os.path.join(str(OUT), "augment_multiseed_stats.txt")

K_FOLDS = 5
R_SEEDS = 3
N_TEST = 400
N_TRAIN = 1280
ALPHA = 0.05
FEATS = ["mel", "mfcc"]
FEAT2PIPE = {"mel": "mel_cnn", "mfcc": "mfcc_cnn"}
FEAT_NICE = {"mel": "log-mel-CNN", "mfcc": "MFCC-CNN"}
METRICS = [("accuracy_pct", "Accuracy (%)"), ("macro_f1_pct", "Macro-F1 (%)")]


def load_pooled_ece():
    """summary.csv 的 pooled ECE（pipeline -> ece_pct_10bins）；clean 折级无 ECE 时回退。"""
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


def paired_map(df, feat, aug, metric):
    sub = df[df.feat == feat]
    if aug is not None:
        sub = sub[sub.aug == aug]
    return {(int(r.seed), int(r.fold)): float(getattr(r, metric)) for r in sub.itertuples()}


def analyze(clean_map, aug_map, metric, lines, label):
    keys = sorted(set(clean_map) & set(aug_map))
    x = np.array([clean_map[k] for k in keys], float)
    y = np.array([aug_map[k] for k in keys], float)
    d = y - x
    n = len(d)
    if n < 2:
        lines.append(f"  {label}: 配对数不足（n={n}），跳过检验。")
        return None
    mean_d, sd_d = float(d.mean()), float(d.std(ddof=1))
    t_plain, p_plain = stats.ttest_rel(y, x)
    t_corr, p_corr, factor = corrected_paired_t(d)
    cohen_d = mean_d / sd_d if sd_d > 0 else float("nan")
    lines.append(f"  {label}（n={n}）")
    lines.append(f"    增强−clean 差值 {mean_d:+.2f}，差值 SD {sd_d:.2f}，Cohen's d {cohen_d:+.2f}；"
                 f"普通 t={t_plain:.3f}, p={p_plain:.4f}；"
                 f"NB 校正 t={t_corr:.3f}, p={p_corr:.4f}（因子 {factor:.3f}）")
    if p_corr < ALPHA:
        lines.append(f"    校正 p<{ALPHA}：差异达显著（{'增强更优' if mean_d > 0 else 'clean 更优'}）。")
    else:
        lines.append(f"    校正 p={p_corr:.4f} ≥ {ALPHA}：未达显著，写为趋势性差异，不宣称等价。")
    return dict(mean_d=mean_d, sd_d=sd_d, cohen_d=cohen_d, p_corr=p_corr)


def main():
    if not os.path.isfile(AUG_CSV):
        raise SystemExit(f"找不到折级结果：{AUG_CSV}，请先运行 augment_multiseed_cnn.py")
    aug_df = pd.read_csv(AUG_CSV)
    clean_df = pd.read_csv(CLEAN_CSV) if os.path.isfile(CLEAN_CSV) else pd.DataFrame()
    pooled_ece = load_pooled_ece()

    augs = sorted(aug_df["aug"].unique())
    rows = []
    lines = [f"Stage 3 · 增强对照多种子结果（{R_SEEDS} 种子 × {K_FOLDS} 折）", ""]

    for aug in augs:
        lines.append(f"===== 增强条件：{aug} =====")
        agg = {}
        for feat in FEATS:
            s = aug_df[(aug_df.aug == aug) & (aug_df.feat == feat)]
            c = clean_df[clean_df.feat == feat] if len(clean_df) else pd.DataFrame()
            if not len(s):
                continue
            acc_m, acc_sd = s.accuracy_pct.mean(), s.accuracy_pct.std(ddof=1)
            f1_m, f1_sd = s.macro_f1_pct.mean(), s.macro_f1_pct.std(ddof=1)
            ece_m = s.ece_pct.mean()
            agg[feat] = dict(acc=acc_m, f1=f1_m, ece=ece_m)
            clean_acc = float(c.accuracy_pct.mean()) if len(c) else np.nan
            clean_f1 = float(c.macro_f1_pct.mean()) if len(c) else np.nan
            clean_ece = (float(pooled_ece.get(FEAT2PIPE[feat], np.nan))) if len(c) else np.nan
            rows.append(dict(
                aug=aug, feat=feat,
                acc_mean=round(acc_m, 2), acc_sd=round(acc_sd, 2),
                f1_mean=round(f1_m, 2), f1_sd=round(f1_sd, 2),
                ece_mean=round(ece_m, 2),
                clean_acc=round(clean_acc, 2), clean_f1=round(clean_f1, 2),
                clean_ece=round(clean_ece, 2),
                d_acc=round(acc_m - clean_acc, 2) if len(c) else np.nan,
                d_f1=round(f1_m - clean_f1, 2) if len(c) else np.nan,
                d_ece=round(ece_m - clean_ece, 2) if len(c) else np.nan))
            lines.append(f"  {FEAT_NICE[feat]}: Acc {acc_m:.1f}±{acc_sd:.1f} | "
                         f"F1 {f1_m:.1f}±{f1_sd:.1f} | ECE {ece_m:.2f}"
                         + (f"（clean Acc {clean_acc:.1f}/F1 {clean_f1:.1f}/ECE {clean_ece:.2f}；"
                            f"ΔAcc {acc_m-clean_acc:+.1f}, ΔF1 {f1_m-clean_f1:+.1f}）"
                            if len(c) else "（无 clean 基线）"))

        # 增强 vs clean 配对检验（两指标 × 两前端）
        if len(clean_df):
            for metric, label in METRICS:
                for feat in FEATS:
                    clean_map = paired_map(clean_df, feat, None, metric)
                    aug_map = paired_map(aug_df, feat, aug, metric)
                    analyze(clean_map, aug_map, metric, lines,
                            f"{FEAT_NICE[feat]} · {label} · {aug} − clean")
            # 前端差距变化
            if "mel" in agg and "mfcc" in agg:
                clean_gap = (clean_df[clean_df.feat == "mfcc"].accuracy_pct.mean()
                             - clean_df[clean_df.feat == "mel"].accuracy_pct.mean())
                aug_gap = agg["mfcc"]["acc"] - agg["mel"]["acc"]
                delta = aug_gap - clean_gap
                if aug_gap < 0:
                    verdict = "增强后 mel 反超 MFCC（差距反转）"
                elif delta < -0.5:
                    verdict = f"前端差距由 {clean_gap:+.1f} 收窄至 {aug_gap:+.1f}（缩小 {abs(delta):.1f} 点）"
                elif delta > 0.5:
                    verdict = f"前端差距由 {clean_gap:+.1f} 扩大至 {aug_gap:+.1f}（扩大 {delta:.1f} 点）"
                else:
                    verdict = f"前端差距基本持平（{clean_gap:+.1f} → {aug_gap:+.1f}）"
                lines.append(f"  前端 Acc 差距（MFCC−mel）：clean {clean_gap:+.1f} → {aug} {aug_gap:+.1f}；{verdict}")
        lines.append("")

    pd.DataFrame(rows).to_csv(SUMMARY_CSV, index=False, encoding="utf-8")

    lines.append("口径备注：")
    lines.append(f"  · 配对数 n={R_SEEDS}×{K_FOLDS}={R_SEEDS*K_FOLDS}；SD 为跨种子×折样本标准差（ddof=1）。")
    lines.append(f"  · NB 校正因子 1/(k·r)+n_test/n_train = 1/({K_FOLDS}×{R_SEEDS})+{N_TEST}/{N_TRAIN}。")
    lines.append("  · clean ECE 为 summary.csv pooled 口径、增强 ECE 为折级均值，仅看方向，不并列成严格可比数字。")
    lines.append("  · 校正后不显著只写趋势，非显著≠等价。")

    with open(STATS_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print("对照表:", SUMMARY_CSV)
    print("检验结果:", STATS_TXT)


if __name__ == "__main__":
    main()
