# -*- coding: utf-8 -*-
"""
S2.1 / S2.2 增强对照五折训练（mel-CNN 与 MFCC-CNN 配对）。

在阶段 1 同一套协议下，只对训练集施加指定增强；验证集与测试集不增强。
两个前端使用完全相同的增强协议与强度，唯一变量仍是前端。

增强开关 AUG（命令行第一个参数）：
  - none            无增强（对照；一般不重跑，clean 结果见主表 summary.csv）
  - specaug        频率 + 时间掩蔽（SpecAugment 特征域版）
  - mixup          batch 内线性插值 + 软标签，Beta(0.2, 0.2)
  - mixup_specaug  两者组合

协议（与 clean 基线一致，保证可配对对照）：
  官方五折；训练池内 80/20 划验证；seed 42；Adam lr 1e-3；batch 32；
  ≤30 epoch；早停 patience 5（看验证损失）；归一化 mean/std 只用训练子集；
  测试折不参与训练、验证或调参。

折级指标落盘 results/augment_per_fold.csv；断点续跑，已完成的
(aug, feat, fold) 自动跳过，中途中断重跑不会重复训练。

用法（仓库根目录）：
    python src/03_fivefold/augment_cnn.py specaug
    python src/03_fivefold/augment_cnn.py mixup
    python src/03_fivefold/augment_cnn.py mixup_specaug
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, OUT, add_model_path  # noqa: E402
import os, time, csv, argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score

add_model_path()
from cnn import SmallCNN  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("训练设备:", device)

META = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")
BATCH, LR, MAX_EPOCH, PATIENCE, SEED = 32, 1e-3, 30, 5, 42
FEATS = ["mel", "mfcc"]
FOLDS = [1, 2, 3, 4, 5]
ECE_BINS = 10

# ---- 增强超参（两前端共用，改动需同步写进论文方法节）----
MIXUP_ALPHA = 0.2          # Beta 分布参数；<=0 关闭 mixup
N_F_MASK = 2               # 每条样本频率掩蔽条数
N_T_MASK = 2               # 每条样本时间掩蔽条数
F_MASK_RATIO = 0.15        # 频率条带长度 / 频率维长度上限
T_MASK_RATIO = 0.20        # 时间条带长度 / 时间维长度上限

CSV_PATH = os.path.join(str(OUT), "augment_per_fold.csv")
FIELDS = ["aug", "feat", "fold", "accuracy_pct", "macro_f1_pct", "ece_pct",
          "best_epoch", "train_min", "peak_mem_mb"]

meta = pd.read_csv(META)
cats = sorted(meta["category"].unique())
cat2idx = {c: i for i, c in enumerate(cats)}
meta["y"] = meta["category"].map(cat2idx)
N_CLASS = len(cats)


def stems(df):
    return df["filename"].str.replace(".wav", "", regex=False).tolist()


class FeatureDS(Dataset):
    def __init__(self, feat_dir, df):
        self.dir, self.stems, self.labels = feat_dir, stems(df), df.y.tolist()

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        x = np.load(os.path.join(self.dir, self.stems[i] + ".npy"))
        return torch.tensor(x).float().unsqueeze(0), self.labels[i]


def split_fold(fold):
    """官方五折 + 训练池内 80/20 划验证；与 clean 基线同一 random_state=42。"""
    test_df = meta[meta.fold == fold].reset_index(drop=True)
    pool = meta[meta.fold != fold]
    tr_full = pool.sample(frac=0.8, random_state=SEED)
    val_df = pool.drop(tr_full.index).reset_index(drop=True)
    tr_df = tr_full.reset_index(drop=True)
    return tr_df, val_df, test_df


def specaugment(xb):
    """频率 + 时间掩蔽，在归一化后的特征图上填 0（即归一化空间的均值位置）。"""
    B, _, F, T = xb.shape
    out = xb.clone()
    for b in range(B):
        for _ in range(N_F_MASK):
            f0 = int(torch.randint(0, F, (1,)).item())
            fw = max(1, int(F * F_MASK_RATIO * torch.rand(1).item()))
            out[b, :, f0:min(F, f0 + fw), :] = 0.0
        for _ in range(N_T_MASK):
            t0 = int(torch.randint(0, T, (1,)).item())
            tw = max(1, int(T * T_MASK_RATIO * torch.rand(1).item()))
            out[b, :, :, t0:min(T, t0 + tw)] = 0.0
    return out


def mixup_batch(xb, yb, alpha):
    """batch 内插值 + 软标签；返回 (混合图, 标签a, 标签b, lambda)。"""
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(xb.size(0), device=xb.device)
    xm = lam * xb + (1.0 - lam) * xb[idx]
    return xm, yb, yb[idx], lam


def expected_calibration_error(labels, probs, bins=ECE_BINS):
    conf = probs.max(1)
    correct = (probs.argmax(1) == labels).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece, n = 0.0, len(labels)
    for b in range(bins):
        m = (conf > edges[b]) & (conf <= edges[b + 1])
        if m.sum() == 0:
            continue
        ece += (m.sum() / n) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def run_one(aug, feat, fold):
    tr_df, val_df, test_df = split_fold(fold)
    feat_dir = os.path.join(BASE, "features", feat)
    tr_loader = DataLoader(FeatureDS(feat_dir, tr_df), batch_size=BATCH, shuffle=True)
    va_loader = DataLoader(FeatureDS(feat_dir, val_df), batch_size=64)
    te_loader = DataLoader(FeatureDS(feat_dir, test_df), batch_size=64)

    allx = np.stack([np.load(os.path.join(feat_dir, s + ".npy")) for s in stems(tr_df)])
    mean, std = float(allx.mean()), float(allx.std()) + 1e-6

    use_mixup = aug in ("mixup", "mixup_specaug")
    use_spec = aug in ("specaug", "mixup_specaug")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    torch.manual_seed(SEED)
    model = SmallCNN(N_CLASS).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    best_val, bad, best_state, best_epoch = 1e9, 0, None, 0

    for epoch in range(1, MAX_EPOCH + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            xb = (xb - mean) / std
            if use_mixup:
                xb, ya, yb2, lam = mixup_batch(xb, yb, MIXUP_ALPHA)
            if use_spec:
                xb = specaugment(xb)
            opt.zero_grad()
            logits = model(xb)
            if use_mixup:
                loss = lam * loss_fn(logits, ya) + (1.0 - lam) * loss_fn(logits, yb2)
            else:
                loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

        model.eval()
        vloss, n = 0.0, 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                xb = (xb - mean) / std
                vloss += loss_fn(model(xb), yb).item() * len(yb)
                n += len(yb)
        vloss /= n
        if vloss < best_val:
            best_val, bad, best_state, best_epoch = vloss, 0, \
                {k: v.clone() for k, v in model.state_dict().items()}, epoch
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()
    labs, probs = [], []
    with torch.no_grad():
        for xb, yb in te_loader:
            xb = xb.to(device)
            xb = (xb - mean) / std
            probs.append(torch.softmax(model(xb), 1).cpu().numpy())
            labs.append(yb.numpy())
    labs = np.concatenate(labs)
    probs = np.concatenate(probs)
    preds = probs.argmax(1)

    acc = float((preds == labs).mean()) * 100.0
    mf1 = float(f1_score(labs, preds, average="macro")) * 100.0
    ece = expected_calibration_error(labs, probs) * 100.0
    elapsed = (time.perf_counter() - t0) / 60.0
    peak_mb = (torch.cuda.max_memory_allocated() / 1024 ** 2) if device.type == "cuda" else 0.0
    return dict(accuracy_pct=round(acc, 2), macro_f1_pct=round(mf1, 2),
                ece_pct=round(ece, 2), best_epoch=best_epoch,
                train_min=round(elapsed, 2), peak_mem_mb=round(peak_mb, 1))


def load_done():
    if not os.path.isfile(CSV_PATH):
        return set()
    old = pd.read_csv(CSV_PATH)
    return set(zip(old["aug"], old["feat"], old["fold"]))


def append_row(row):
    new = not os.path.isfile(CSV_PATH)
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def summarize(aug):
    df = pd.read_csv(CSV_PATH)
    sub = df[df.aug == aug]
    print(f"\n===== 增强条件 [{aug}] 汇总 =====")
    for feat in FEATS:
        s = sub[sub.feat == feat]
        if not len(s):
            continue
        print(f"[{feat}-CNN] 折数 {len(s)} | Acc {s.accuracy_pct.mean():.1f} ± {s.accuracy_pct.std(ddof=1):.1f} | "
              f"F1 {s.macro_f1_pct.mean():.1f} ± {s.macro_f1_pct.std(ddof=1):.1f} | "
              f"ECE {s.ece_pct.mean():.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("aug", nargs="?", default="specaug",
                    choices=["none", "specaug", "mixup", "mixup_specaug"])
    args = ap.parse_args()
    aug = args.aug

    done = load_done()
    total = len(FEATS) * len(FOLDS)
    print(f"增强对照开始：条件 [{aug}]，{len(FEATS)} 前端 × {len(FOLDS)} 折 = {total} 折；已完成 {len(done)} 折。")
    for feat in FEATS:
        for fold in FOLDS:
            if (aug, feat, fold) in done:
                print(f"{aug} {feat} fold{fold} 已存在，跳过")
                continue
            res = run_one(aug, feat, fold)
            row = dict(aug=aug, feat=feat, fold=fold, **res)
            append_row(row)
            done.add((aug, feat, fold))
            print(f"{aug} {feat} fold{fold} | Acc {res['accuracy_pct']:.1f} | F1 {res['macro_f1_pct']:.1f} | "
                  f"ECE {res['ece_pct']:.2f} | ep {res['best_epoch']} | {res['train_min']:.1f} min | "
                  f"{res['peak_mem_mb']:.0f} MB")
    summarize(aug)
    print("增强训练完成，折级结果:", CSV_PATH)
