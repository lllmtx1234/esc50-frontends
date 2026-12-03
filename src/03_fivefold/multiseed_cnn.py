# -*- coding: utf-8 -*-
"""
S1.1 / S1.2 多种子五折交叉验证（mel-CNN 与 MFCC-CNN 配对）。

协议与单种子五折评估完全一致，只把固定种子改成种子列表，两前端在同一
种子、同一折上配对训练，保证 mel 与 MFCC 的对比是配对的。

种子：42（原始基线）、1、2，共 3 个；5 折 × 2 前端 × 3 种子 = 30 折。
折级指标落盘 results/multiseed_per_fold.csv；断点续跑，已完成的
(seed, feat, fold) 自动跳过，中途中断重跑不会重复训练。

用法（仓库根目录）：
    python src/03_fivefold/multiseed_cnn.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, OUT, add_model_path  # noqa: E402
import os, time, csv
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
BATCH, LR, MAX_EPOCH, PATIENCE = 32, 1e-3, 30, 5
SEEDS = [42, 1, 2]
FEATS = ["mel", "mfcc"]
FOLDS = [1, 2, 3, 4, 5]

CSV_PATH = os.path.join(str(OUT), "multiseed_per_fold.csv")
FIELDS = ["seed", "feat", "fold", "accuracy_pct", "macro_f1_pct",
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


def split_fold(fold, seed):
    """官方五折 + 训练池内 80/20 划验证；验证划分随种子变化，保证两前端配对一致。"""
    test_df = meta[meta.fold == fold].reset_index(drop=True)
    pool = meta[meta.fold != fold]
    tr_full = pool.sample(frac=0.8, random_state=seed)
    val_df = pool.drop(tr_full.index).reset_index(drop=True)
    tr_df = tr_full.reset_index(drop=True)
    return tr_df, val_df, test_df


def run_one(feat, fold, seed):
    tr_df, val_df, test_df = split_fold(fold, seed)
    feat_dir = os.path.join(BASE, "features", feat)
    tr_loader = DataLoader(FeatureDS(feat_dir, tr_df), batch_size=BATCH, shuffle=True)
    va_loader = DataLoader(FeatureDS(feat_dir, val_df), batch_size=64)
    te_loader = DataLoader(FeatureDS(feat_dir, test_df), batch_size=64)

    allx = np.stack([np.load(os.path.join(feat_dir, s + ".npy")) for s in stems(tr_df)])
    mean, std = float(allx.mean()), float(allx.std()) + 1e-6

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    torch.manual_seed(seed)
    model = SmallCNN(N_CLASS).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    best_val, bad, best_state, best_epoch = 1e9, 0, None, 0

    for epoch in range(1, MAX_EPOCH + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss_fn(model((xb - mean) / std), yb).backward()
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
            best_val, bad, best_state, best_epoch = vloss, 0, {k: v.clone() for k, v in model.state_dict().items()}, epoch
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()
    labs, preds = [], []
    with torch.no_grad():
        for xb, yb in te_loader:
            xb = xb.to(device)
            preds.append(model((xb - mean) / std).argmax(1).cpu().numpy())
            labs.append(yb.numpy())
    labs = np.concatenate(labs)
    preds = np.concatenate(preds)

    acc = float((preds == labs).mean()) * 100.0
    mf1 = float(f1_score(labs, preds, average="macro")) * 100.0
    elapsed = (time.perf_counter() - t0) / 60.0
    peak_mb = (torch.cuda.max_memory_allocated() / 1024 ** 2) if device.type == "cuda" else 0.0
    return dict(accuracy_pct=round(acc, 2), macro_f1_pct=round(mf1, 2),
                best_epoch=best_epoch, train_min=round(elapsed, 2),
                peak_mem_mb=round(peak_mb, 1))


def load_done():
    if not os.path.isfile(CSV_PATH):
        return set()
    old = pd.read_csv(CSV_PATH)
    return set(zip(old["seed"], old["feat"], old["fold"]))


def append_row(row):
    new = not os.path.isfile(CSV_PATH)
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def summarize():
    df = pd.read_csv(CSV_PATH)
    print("\n===== 多种子汇总 =====")
    for feat in FEATS:
        sub = df[df.feat == feat]
        print(f"[{feat}-CNN] 折数 {len(sub)} | Acc {sub.accuracy_pct.mean():.1f} ± {sub.accuracy_pct.std(ddof=1):.1f} | "
              f"Macro-F1 {sub.macro_f1_pct.mean():.1f} ± {sub.macro_f1_pct.std(ddof=1):.1f}")
        for seed in SEEDS:
            s = sub[sub.seed == seed]
            if len(s):
                print(f"  seed {seed}: Acc {s.accuracy_pct.mean():.1f} | F1 {s.macro_f1_pct.mean():.1f}")


if __name__ == "__main__":
    done = load_done()
    total = len(SEEDS) * len(FEATS) * len(FOLDS)
    print(f"多种子五折开始：{len(SEEDS)} 种子 × {len(FEATS)} 前端 × {len(FOLDS)} 折 = {total} 折；已完成 {len(done)} 折。")
    for seed in SEEDS:
        for feat in FEATS:
            for fold in FOLDS:
                if (seed, feat, fold) in done:
                    print(f"seed {seed} {feat} fold{fold} 已存在，跳过")
                    continue
                res = run_one(feat, fold, seed)
                row = dict(seed=seed, feat=feat, fold=fold, **res)
                append_row(row)
                done.add((seed, feat, fold))
                print(f"seed {seed} {feat} fold{fold} | Acc {res['accuracy_pct']:.1f} | F1 {res['macro_f1_pct']:.1f} | "
                      f"ep {res['best_epoch']} | {res['train_min']:.1f} min | {res['peak_mem_mb']:.0f} MB")
    summarize()
    print("多种子训练完成，折级结果:", CSV_PATH)
