# -*- coding: utf-8 -*-
"""
Stage 3 · 主五折模型概率落盘（供主模型温度缩放与混淆对分析）。

现有 R6 校准用的是 in-field seed-42 鲁棒性模型（rob_*.npz），与主五折模型
不是同一组权重。本脚本重训主五折协议下的 mel / mfcc 模型（seed 42，官方五折），
把验证折与测试折 softmax 概率落盘，使温度缩放与混淆矩阵基于主模型本身。

落盘：
  results/weights/main_{feat}_fold{k}.pt         最优 state_dict + mean/std
  results/preds/main_{feat}_fold{k}_val.npz      验证折 lab/prob（温度拟合用）
  results/preds/main_{feat}_fold{k}_clean.npz    测试折 lab/prob（评估用）

协议与 fivefold_cnn.py 一致：训练池 80/20 划验证（random_state=42）；
Adam 1e-3；batch 32；≤30 epoch；早停 patience 5；测试折不参与训练/验证/调参。

用法（仓库根目录）：
    python src/07_stage3/main_model_probs.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, OUT, add_model_path, BATCH, LR, MAX_EPOCH, PATIENCE, SEED  # noqa: E402
import os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

add_model_path()
from cnn import SmallCNN  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("训练设备:", device)

META = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")
FEATS = ["mel", "mfcc"]
FOLDS = list(range(1, 6))
PRED_DIR = os.path.join(OUT, "preds")
W_DIR = os.path.join(OUT, "weights")
os.makedirs(PRED_DIR, exist_ok=True)
os.makedirs(W_DIR, exist_ok=True)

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
    test_df = meta[meta.fold == fold].reset_index(drop=True)
    pool = meta[meta.fold != fold]
    tr_full = pool.sample(frac=0.8, random_state=SEED)
    val_df = pool.drop(tr_full.index).reset_index(drop=True)
    tr_df = tr_full.reset_index(drop=True)
    return tr_df, val_df, test_df


def collect_probs(model, mean, std, loader):
    model.eval()
    labs, probs = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            probs.append(torch.softmax(model((xb - mean) / std), 1).cpu().numpy())
            labs.append(yb.numpy())
    return np.concatenate(labs), np.concatenate(probs)


def run_one(feat, fold):
    tr_df, val_df, test_df = split_fold(fold)
    feat_dir = os.path.join(BASE, "features", feat)
    wpt = os.path.join(W_DIR, f"main_{feat}_fold{fold}.pt")
    val_npz = os.path.join(PRED_DIR, f"main_{feat}_fold{fold}_val.npz")
    clean_npz = os.path.join(PRED_DIR, f"main_{feat}_fold{fold}_clean.npz")

    allx = np.stack([np.load(os.path.join(feat_dir, s + ".npy")) for s in stems(tr_df)])
    mean, std = float(allx.mean()), float(allx.std()) + 1e-6

    model = SmallCNN(N_CLASS).to(device)
    if os.path.isfile(wpt):
        ckpt = torch.load(wpt, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        mean, std = float(ckpt["mean"]), float(ckpt["std"])
        print(f"[{feat}] fold{fold} 加载已存权重")
    else:
        tr_loader = DataLoader(FeatureDS(feat_dir, tr_df), batch_size=BATCH, shuffle=True)
        va_loader = DataLoader(FeatureDS(feat_dir, val_df), batch_size=64)
        torch.manual_seed(SEED)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        loss_fn = nn.CrossEntropyLoss()
        best_val, bad, best_state, best_epoch = 1e9, 0, None, 0
        t0 = time.perf_counter()
        for epoch in range(1, MAX_EPOCH + 1):
            model.train()
            for xb, yb in tr_loader:
                xb, yb = xb.to(device), yb.to(device)
                xb = (xb - mean) / std
                opt.zero_grad()
                loss_fn(model(xb), yb).backward()
                opt.step()
            model.eval()
            vloss, n = 0.0, 0
            with torch.no_grad():
                for xb, yb in va_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    vloss += loss_fn(model((xb - mean) / std), yb).item() * len(yb)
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
        torch.save({"state_dict": best_state, "mean": mean, "std": std, "fold": fold}, wpt)
        print(f"[{feat}] fold{fold} 训练完成 ({(time.perf_counter()-t0)/60:.1f} min, ep {best_epoch})")

    if not os.path.isfile(val_npz):
        va_loader = DataLoader(FeatureDS(feat_dir, val_df), batch_size=64)
        vlabs, vprobs = collect_probs(model, mean, std, va_loader)
        np.savez_compressed(val_npz, lab=vlabs, prob=vprobs)
    if not os.path.isfile(clean_npz):
        te_loader = DataLoader(FeatureDS(feat_dir, test_df), batch_size=64)
        labs, probs = collect_probs(model, mean, std, te_loader)
        np.savez_compressed(clean_npz, lab=labs, prob=probs)
        acc = float((probs.argmax(1) == labs).mean()) * 100.0
        print(f"[{feat}] fold{fold} 测试 Acc {acc:.1f}%，概率已落盘")


if __name__ == "__main__":
    for feat in FEATS:
        for fold in FOLDS:
            run_one(feat, fold)
    print("主五折模型概率落盘完成，目录:", PRED_DIR)
