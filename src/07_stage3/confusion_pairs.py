# -*- coding: utf-8 -*-
"""
Stage 3 · 代表性混淆对分析（mel / mfcc 两前端对比）。

读取 main_model_probs.py 落盘的主五折测试折概率（main_*_clean.npz），
汇总五折混淆矩阵，列出两前端各自最易混淆的类别对，并对比逐类 F1。
不重训，纯推理后处理。

输出：
  results/confusion_pairs.txt      Top 混淆对 + 逐类 F1 对比摘要
  results/confusion_pairs.csv      逐类 F1（两前端 + 差值）

前置：先跑 src/07_stage3/main_model_probs.py。
用法（仓库根目录）：
    python src/07_stage3/confusion_pairs.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, OUT  # noqa: E402
import os
import numpy as np
import pandas as pd

META = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")
PRED_DIR = os.path.join(OUT, "preds")
FEATS = ["mel", "mfcc"]
N_FOLDS = 5
TOP_PAIRS = 10

meta = pd.read_csv(META)
cats = sorted(meta["category"].unique())
cat2idx = {c: i for i, c in enumerate(cats)}
idx2cat = {i: c for c, i in cat2idx.items()}


def load_clean(feat):
    labs, probs = [], []
    for k in range(1, N_FOLDS + 1):
        p = os.path.join(PRED_DIR, f"main_{feat}_fold{k}_clean.npz")
        if not os.path.isfile(p):
            return None, None
        z = np.load(p)
        labs.append(z["lab"]); probs.append(z["prob"])
    return np.concatenate(labs), np.concatenate(probs)


def per_class_f1(lab, pred, K):
    f1 = np.zeros(K)
    for k in range(K):
        tp = float(((pred == k) & (lab == k)).sum())
        fp = float(((pred == k) & (lab != k)).sum())
        fn = float(((pred != k) & (lab == k)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1[k] = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return f1


def confusion_pairs(lab, pred, K):
    cm = np.zeros((K, K), dtype=int)
    for t, p in zip(lab, pred):
        cm[t, p] += 1
    pairs = []
    for t in range(K):
        for p in range(K):
            if t != p and cm[t, p] > 0:
                pairs.append((int(cm[t, p]), idx2cat[t], idx2cat[p]))
    pairs.sort(key=lambda x: -x[0])
    return cm, pairs[:TOP_PAIRS]


def main():
    K = len(cats)
    f1_by_feat, pairs_by_feat, acc_by_feat = {}, {}, {}
    lines = ["Stage 3 · 主五折模型代表性混淆对（五折 pooled）", ""]

    for feat in FEATS:
        lab, prob = load_clean(feat)
        if lab is None:
            lines.append(f"[{feat}] 缺少 main npz，请先跑 main_model_probs.py，跳过。")
            print(lines[-1])
            continue
        pred = prob.argmax(1)
        f1_by_feat[feat] = per_class_f1(lab, pred, K)
        _, pairs_by_feat[feat] = confusion_pairs(lab, pred, K)
        acc_by_feat[feat] = float((pred == lab).mean()) * 100.0

        lines.append(f"== {feat}  (Acc {acc_by_feat[feat]:.1f}%) ==")
        for cnt, t, p in pairs_by_feat[feat]:
            lines.append(f"  {t} -> {p}  ({cnt} 次)")
        lines.append("")
        print(f"[{feat}] Acc {acc_by_feat[feat]:.1f}%，Top 混淆对已列出")

    # 逐类 F1 对比 CSV
    if len(f1_by_feat) == 2:
        rows = []
        for k in range(K):
            rows.append(dict(
                category=idx2cat[k],
                f1_mel=round(float(f1_by_feat["mel"][k]) * 100, 1),
                f1_mfcc=round(float(f1_by_feat["mfcc"][k]) * 100, 1),
                delta=round(float(f1_by_feat["mfcc"][k] - f1_by_feat["mel"][k]) * 100, 1),
            ))
        df = pd.DataFrame(rows).sort_values("delta")
        csv_path = os.path.join(str(OUT), "confusion_pairs.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8")
        lines.append("逐类 F1 差距最大的 5 类（MFCC − mel，负=mel 更好）：")
        for _, r in df.head(5).iterrows():
            lines.append(f"  {r.category:<22} mel {r.f1_mel:.1f}  mfcc {r.f1_mfcc:.1f}  Δ {r.delta:+.1f}")
        lines.append("")
        print("逐类 F1 对比:", csv_path)

    lines.append("口径备注：混淆对基于主五折模型五折合并预测；计数为clip次数，非配对检验。")
    txt_path = os.path.join(str(OUT), "confusion_pairs.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print("混淆对文本:", txt_path)


if __name__ == "__main__":
    main()
