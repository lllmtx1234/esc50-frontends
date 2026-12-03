# -*- coding: utf-8 -*-
"""
S2.3 增强 / 无增强对照汇总。

读取 results/augment_per_fold.csv（augment_cnn.py 产出），与 clean 基线
results/summary.csv 对照，输出：
  1) results/augment_summary.csv  每条件、每前端 Acc / Macro-F1 / ECE 及相对 clean 的差值
  2) results/augment_stats.txt     对照表 + 前端差距在增强前后的变化（缩小 / 反转 / 扩大）

口径备注：
  · Acc / F1 为五折折级均值 ± 样本标准差（ddof=1）；F1 用折级 macro-F1 均值，
    与 clean 基线 macro_f1_mean_pct 同口径。
  · clean ECE 为五折合并 pooled 口径；增强 ECE 为折级 ECE 均值，两者口径不完全等同，
    只作趋势参考，不在论文里并列成严格可比数字。
  · 阶段 2 是趋势对照，不做配对显著检验；结论只写差距方向变化，不断言显著。

用法（仓库根目录）：
    python src/06_metrics_figures/augment_stats.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT  # noqa: E402
import os
import numpy as np
import pandas as pd

PER_FOLD_CSV = os.path.join(str(OUT), "augment_per_fold.csv")
CLEAN_CSV = os.path.join(str(OUT), "summary.csv")
SUMMARY_CSV = os.path.join(str(OUT), "augment_summary.csv")
STATS_TXT = os.path.join(str(OUT), "augment_stats.txt")

FEAT2PIPE = {"mel": "mel_cnn", "mfcc": "mfcc_cnn"}
FEATS = ["mel", "mfcc"]


def load_clean():
    """clean 基线：折级 Acc/F1 均值与 pooled ECE。"""
    clean = {}
    if not os.path.isfile(CLEAN_CSV):
        return clean
    df = pd.read_csv(CLEAN_CSV)
    for feat, pipe in FEAT2PIPE.items():
        row = df[df.pipeline == pipe]
        if len(row):
            r = row.iloc[0]
            clean[feat] = dict(
                acc=float(r["accuracy_mean_pct"]),
                f1=float(r["macro_f1_mean_pct"]),
                ece=float(r["ece_pct_10bins"]),
            )
    return clean


def main():
    if not os.path.isfile(PER_FOLD_CSV):
        raise SystemExit(f"找不到折级结果：{PER_FOLD_CSV}，请先运行 augment_cnn.py")

    df = pd.read_csv(PER_FOLD_CSV)
    clean = load_clean()
    lines = ["增强 / 无增强对照结果（MFCC − mel）", ""]

    rows = []
    augs = sorted(df["aug"].unique())
    for aug in augs:
        sub = df[df.aug == aug]
        lines.append(f"===== 增强条件：{aug} =====")
        agg = {}
        for feat in FEATS:
            s = sub[sub.feat == feat]
            if not len(s):
                continue
            acc_m, acc_sd = s.accuracy_pct.mean(), s.accuracy_pct.std(ddof=1)
            f1_m, f1_sd = s.macro_f1_pct.mean(), s.macro_f1_pct.std(ddof=1)
            ece_m = s.ece_pct.mean()
            agg[feat] = dict(acc=acc_m, acc_sd=acc_sd, f1=f1_m, f1_sd=f1_sd, ece=ece_m)
            c = clean.get(feat, {})
            rows.append(dict(
                aug=aug, feat=feat,
                acc_mean=round(acc_m, 2), acc_sd=round(acc_sd, 2),
                f1_mean=round(f1_m, 2), f1_sd=round(f1_sd, 2),
                ece_mean=round(ece_m, 2),
                clean_acc=round(c.get("acc", np.nan), 2),
                clean_f1=round(c.get("f1", np.nan), 2),
                clean_ece=round(c.get("ece", np.nan), 2),
                d_acc=round(acc_m - c["acc"], 2) if c else np.nan,
                d_f1=round(f1_m - c["f1"], 2) if c else np.nan,
                d_ece=round(ece_m - c["ece"], 2) if c else np.nan,
            ))
            lines.append(
                f"  {feat}-CNN: Acc {acc_m:.1f}±{acc_sd:.1f} | F1 {f1_m:.1f}±{f1_sd:.1f} | "
                f"ECE {ece_m:.2f}"
                + (f"  （clean Acc {c['acc']:.1f} / F1 {c['f1']:.1f} / ECE {c['ece']:.2f}；"
                   f"ΔAcc {acc_m - c['acc']:+.1f}, ΔF1 {f1_m - c['f1']:+.1f}, ΔECE {ece_m - c['ece']:+.2f}）"
                   if c else "  （无 clean 基线可对照）"))

        # 前端差距：clean vs aug
        if "mel" in agg and "mfcc" in agg and "mel" in clean and "mfcc" in clean:
            clean_gap = clean["mfcc"]["acc"] - clean["mel"]["acc"]
            aug_gap = agg["mfcc"]["acc"] - agg["mel"]["acc"]
            delta = aug_gap - clean_gap
            if aug_gap < 0:
                verdict = "增强后 mel 反超 MFCC（差距反转）"
            elif delta < -0.5:
                verdict = f"增强后前端差距由 {clean_gap:+.1f} 收窄至 {aug_gap:+.1f}（缩小 {abs(delta):.1f} 点）"
            elif delta > 0.5:
                verdict = f"增强后前端差距由 {clean_gap:+.1f} 扩大至 {aug_gap:+.1f}（扩大 {delta:.1f} 点）"
            else:
                verdict = f"增强后前端差距基本持平（{clean_gap:+.1f} → {aug_gap:+.1f}）"
            lines.append(f"  前端 Acc 差距（MFCC−mel）：clean {clean_gap:+.1f} → {aug} {aug_gap:+.1f}；{verdict}")
        lines.append("")

    pd.DataFrame(rows).to_csv(SUMMARY_CSV, index=False, encoding="utf-8")

    lines.append("口径备注：")
    lines.append("  · 阶段 2 为趋势对照，5 折样本不做配对显著检验；Δ 为折级均值差，非显著结论。")
    lines.append("  · ECE clean 为 pooled 口径、增强为折级均值，仅看方向，不并列成严格可比数字。")
    lines.append("  · 增强只作用于训练集；验证集与测试集与 clean 完全一致。")

    with open(STATS_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print("对照表:", SUMMARY_CSV)
    print("检验结果:", STATS_TXT)


if __name__ == "__main__":
    main()
