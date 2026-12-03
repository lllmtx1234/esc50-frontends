# -*- coding: utf-8 -*-
"""
Per-class F1 and expected calibration error (ECE, 10 bins).
逐类 F1 + 混淆矩阵 Top 对 + ECE 校准
  只用一个模型（MFCC-CNN，整体最强）做五折训练 + 测试折推理，
  汇总 50 类的 per-class F1、单独报告安全相关类、最易混淆的 Top 对、一个 ECE 数字。
规则与五折评估阶段完全一致：训练折内划 20% 验证、早停 5 轮、测试折不碰、种子固定。
输出：自动保存到 run_per_class_metrics.txt
用法：
    cd <repo-root>
    python per_class_metrics.py
预计总耗时 2-3 小时（CPU）：MFCC-CNN 五折训练（约等于五折评估的 MFCC 部分）。
优化版（后面有时间再做）：混淆矩阵热力图、mel vs MFCC 逐类对比、ECE 分 bin 曲线。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import os, sys, numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader

add_model_path()
from cnn import SmallCNN
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("训练设备:", device)
META = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")
FEAT = "mfcc"   # 简单版只跑最强特征；优化版再补 mel 对比
BATCH, LR, MAX_EPOCH, PATIENCE = 32, 1e-3, 30, 5

# 安全相关类（关键词匹配，防止类别名大小写/命名差异）
SAFETY_KEYWORDS = ["alarm", "siren", "glass", "dog", "footstep", "cough"]
ECE_BINS = 10

meta = pd.read_csv(META)
cats = sorted(meta["category"].unique())
cat2idx = {c: i for i, c in enumerate(cats)}
meta["y"] = meta["category"].map(cat2idx)
idx2cat = {i: c for c, i in cat2idx.items()}

def stems(df): return df["filename"].str.replace(".wav", "", regex=False).tolist()

class FeatureDS(Dataset):
    def __init__(self, feat_dir, df):
        self.dir, self.stems, self.labels = feat_dir, stems(df), df.y.tolist()
    def __len__(self): return len(self.stems)
    def __getitem__(self, i):
        x = np.load(os.path.join(self.dir, self.stems[i] + ".npy"))
        return torch.tensor(x).float().unsqueeze(0), self.labels[i]

def train_and_collect(fold, log):
    """训练第 fold 折，返回该折测试样本的 (真标签, softmax 概率)。"""
    feat_dir = os.path.join(BASE, "features", FEAT)
    test_df = meta[meta.fold == fold].reset_index(drop=True)
    pool = meta[meta.fold != fold]
    tr_full = pool.sample(frac=0.8, random_state=42)
    val_df = pool.drop(tr_full.index).reset_index(drop=True)
    tr_df = tr_full.reset_index(drop=True)
    train_loader = DataLoader(FeatureDS(feat_dir, tr_df), batch_size=BATCH, shuffle=True)
    val_loader   = DataLoader(FeatureDS(feat_dir, val_df), batch_size=64)
    test_loader  = DataLoader(FeatureDS(feat_dir, test_df), batch_size=64)
    allx = np.stack([np.load(os.path.join(feat_dir, s + ".npy")) for s in stems(tr_df)])
    mean = float(allx.mean()); std = float(allx.std()) + 1e-6
    torch.manual_seed(42)
    model = SmallCNN(50).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    best_val, bad, best_state = 1e9, 0, None
    for epoch in range(1, MAX_EPOCH + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss_fn(model((xb - mean) / std), yb).backward(); opt.step()
        model.eval(); vloss, n = 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                vloss += loss_fn(model((xb - mean) / std), yb).item() * len(yb); n += len(yb)
        vloss /= n
        if vloss < best_val:
            best_val, bad, best_state = vloss, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE: break
        line = f"fold{fold} epoch {epoch}/{MAX_EPOCH} val_loss={vloss:.4f} best={best_val:.4f} bad={bad}"
        print(line); log.append(line)
    model.load_state_dict(best_state)
    model.eval()
    labels, probs = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            probs.append(torch.softmax(model((xb - mean) / std), 1).cpu().numpy())
            labels.append(yb.cpu().numpy())
    labels = np.concatenate(labels); probs = np.concatenate(probs)
    acc = float((probs.argmax(1) == labels).mean())
    line = f"[MFCC] fold{fold} 测试准确率: {acc*100:.1f}%"
    print(line); log.append(line)
    return labels, probs

def summarize(labels_all, probs_all, log):
    n = len(labels_all); K = probs_all.shape[1]
    preds = probs_all.argmax(1)
    conf = probs_all.max(1)
    correct = (preds == labels_all).astype(float)
    cm = np.zeros((K, K), dtype=int)
    for t, p in zip(labels_all, preds): cm[t, p] += 1
    # 每类 precision / recall / F1
    rows = []
    macro_f1 = 0.0
    for k in range(K):
        tp = float(((preds == k) & (labels_all == k)).sum())
        fp = float(((preds == k) & (labels_all != k)).sum())
        fn = float(((preds != k) & (labels_all == k)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec  = tp / (tp + fn) if (tp + fn) else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        macro_f1 += f1
        rows.append((idx2cat[k], prec, rec, f1, int(tp), int(tp + fn)))
    macro_f1 /= K
    # ECE（10 bins）
    edges = np.linspace(0.0, 1.0, ECE_BINS + 1)
    ece = 0.0
    for b in range(ECE_BINS):
        m = (conf > edges[b]) & (conf <= edges[b + 1])
        if m.sum() == 0: continue
        ece += (m.sum() / n) * abs(correct[m].mean() - conf[m].mean())
    # 最易混淆 Top 对（非对角）
    pairs = []
    for t in range(K):
        for p in range(K):
            if t != p and cm[t, p] > 0:
                pairs.append((int(cm[t, p]), idx2cat[t], idx2cat[p]))
    pairs.sort(key=lambda x: -x[0])
    # 安全相关类（rows 每项为 6 元组：(类名, prec, rec, f1, TP, support)，只按第 0 项类名过滤）
    safety = [r for r in rows if any(kw in r[0].lower() for kw in SAFETY_KEYWORDS)]
    return rows, macro_f1, ece, pairs[:8], safety, conf

def write_report(rows, macro_f1, ece, pairs, safety, conf, log):
    acc_overall = float((conf > 0).mean())  # 占位无用，忽略
    lines = []
    lines.append(f"=== 逐类 F1（50 类，MFCC-CNN 五折汇总）===")
    lines.append(f"{'category':<22} {'prec':>6} {'rec':>6} {'f1':>6} {'TP':>4} {'support':>7}")
    for c, prec, rec, f1, tp, sup in rows:
        lines.append(f"{c:<22} {prec*100:5.1f}% {rec*100:5.1f}% {f1*100:5.1f}% {tp:4d} {sup:7d}")
    lines.append(f"")
    lines.append(f"Macro-F1 (50 类平均): {macro_f1*100:.1f}%")
    lines.append(f"ECE（期望校准误差, {ECE_BINS} bins）: {ece*100:.2f}%")
    lines.append(f"")
    lines.append(f"=== 安全相关类别单独报告（养老场景亮点）===")
    lines.append(f"{'category':<22} {'prec':>6} {'rec':>6} {'f1':>6}")
    for c, prec, rec, f1, tp, sup in safety:
        lines.append(f"{c:<22} {prec*100:5.1f}% {rec*100:5.1f}% {f1*100:5.1f}%")
    lines.append(f"")
    lines.append(f"=== 最易混淆的类别对（真类 -> 被误认为）Top {len(pairs)} ===")
    for cnt, t, p in pairs:
        lines.append(f"  {t} -> {p}  （{cnt} 次）")
    lines.append(f"完成。逐类 F1、安全类报告、混淆 Top 对、ECE 已生成。")
    out = os.path.join(OUT, "run_per_class_metrics.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    for ln in lines:
        print(ln)
    print("结果已自动保存到:", out)
    log.extend(lines)

def save_fold(fold, lab, prob):
    np.savez(os.path.join(OUT, f"perclass_fold{fold}.npz"), lab=lab, prob=prob)

def load_fold(fold):
    z = np.load(os.path.join(OUT, f"perclass_fold{fold}.npz"))
    return z["lab"], z["prob"]

if __name__ == "__main__":
    print("逐类 F1 + 混淆矩阵 + ECE 开始（只用 MFCC-CNN 五折）。预计 2-3 小时（CPU），别按 Ctrl+C。")
    print("每折训练完会立即保存 perclass_fold*.npz；若中途崩溃，重跑会自动跳过已完成的折。")
    log = []
    labels_all, probs_all = [], []
    for fold in range(1, 6):
        npz = os.path.join(OUT, f"perclass_fold{fold}.npz")
        if os.path.isfile(npz):
            lab, prob = load_fold(fold)
            print(f"fold{fold} 已有 checkpoint，跳过训练")
        else:
            lab, prob = train_and_collect(fold, log)
            save_fold(fold, lab, prob)
        labels_all.append(lab); probs_all.append(prob)
    labels_all = np.concatenate(labels_all)
    probs_all = np.concatenate(probs_all)
    rows, macro_f1, ece, pairs, safety, conf = summarize(labels_all, probs_all, log)
    write_report(rows, macro_f1, ece, pairs, safety, conf, log)
