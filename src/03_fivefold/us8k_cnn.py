# -*- coding: utf-8 -*-
"""
Stage 3 · UrbanSound8K 十折前端对照（mel-CNN 与 MFCC-CNN 配对）。

复用阶段 1 同一套小 CNN 与训练预算，唯一变量仍是前端；无增强。
官方十折：每次留 1 折做测试，其余 9 折为训练池，池内再 80/20 划验证。
协议与 ESC-50 clean 基线一致：seed 42；Adam lr 1e-3；batch 32；≤30 epoch；
早停 patience 5（看验证损失）；归一化 mean/std 只用训练子集；测试折不参与
训练、验证或调参。

折级指标落盘 results/us8k_per_fold.csv；断点续跑，已完成的
(feat, fold) 自动跳过，中途中断重跑不会重复训练。

用法（仓库根目录）：
    python src/03_fivefold/us8k_cnn.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (US8K_META, US8K_FEATS, OUT, add_model_path,
                    BATCH, LR, MAX_EPOCH, PATIENCE, SEED,
                    US8K_N_CLASS)  # noqa: E402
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

FEATS = ["mel", "mfcc"]
FOLDS = list(range(1, 11))
ECE_BINS = 10

CSV_PATH = os.path.join(str(OUT), "us8k_per_fold.csv")
FIELDS = ["feat", "fold", "accuracy_pct", "macro_f1_pct", "ece_pct",
          "best_epoch", "train_min", "peak_mem_mb"]

meta = pd.read_csv(US8K_META)
# classID 本身就是 0-9 的类别编号，直接作为标签
meta["y"] = meta["classID"].astype(int)
assert meta["y"].nunique() == US8K_N_CLASS, "US8K 类别数应为 10"


def stems(df):
    return df["slice_file_name"].str.replace(".wav", "", regex=False).tolist()


class FeatureDS(Dataset):
    def __init__(self, feat_dir, df):
        self.dir, self.stems, self.labels = feat_dir, stems(df), df.y.tolist()

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        x = np.load(os.path.join(self.dir, self.stems[i] + ".npy"))
        return torch.tensor(x).float().unsqueeze(0), self.labels[i]


def split_fold(fold):
    """官方十折 + 训练池内 80/20 划验证；random_state=42，与 ESC-50 同口径。"""
    test_df = meta[meta.fold == fold].reset_index(drop=True)
    pool = meta[meta.fold != fold]
    tr_full = pool.sample(frac=0.8, random_state=SEED)
    val_df = pool.drop(tr_full.index).reset_index(drop=True)
    tr_df = tr_full.reset_index(drop=True)
    return tr_df, val_df, test_df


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


def run_one(feat, fold):
    tr_df, val_df, test_df = split_fold(fold)
    feat_dir = os.path.join(str(US8K_FEATS), feat)
    tr_loader = DataLoader(FeatureDS(feat_dir, tr_df), batch_size=BATCH, shuffle=True)
    va_loader = DataLoader(FeatureDS(feat_dir, val_df), batch_size=64)
    te_loader = DataLoader(FeatureDS(feat_dir, test_df), batch_size=64)

    allx = np.stack([np.load(os.path.join(feat_dir, s + ".npy")) for s in stems(tr_df)])
    mean, std = float(allx.mean()), float(allx.std()) + 1e-6

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    torch.manual_seed(SEED)
    model = SmallCNN(US8K_N_CLASS).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    best_val, bad, best_state, best_epoch = 1e9, 0, None, 0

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
    model.eval()
    labs, probs = [], []
    with torch.no_grad():
        for xb, yb in te_loader:
            xb = xb.to(device)
            probs.append(torch.softmax(model((xb - mean) / std), 1).cpu().numpy())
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
    return set(zip(old["feat"], old["fold"]))


def append_row(row):
    new = not os.path.isfile(CSV_PATH)
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def summarize():
    df = pd.read_csv(CSV_PATH)
    print("\n===== US8K 汇总 =====")
    for feat in FEATS:
        s = df[df.feat == feat]
        if not len(s):
            continue
        print(f"[{feat}-CNN] 折数 {len(s)} | Acc {s.accuracy_pct.mean():.1f} ± {s.accuracy_pct.std(ddof=1):.1f} | "
              f"F1 {s.macro_f1_pct.mean():.1f} ± {s.macro_f1_pct.std(ddof=1):.1f} | "
              f"ECE {s.ece_pct.mean():.2f}")


if __name__ == "__main__":
    done = load_done()
    total = len(FEATS) * len(FOLDS)
    print(f"US8K 十折对照开始：{len(FEATS)} 前端 × {len(FOLDS)} 折 = {total} 折；已完成 {len(done)} 折。")
    for feat in FEATS:
        for fold in FOLDS:
            if (feat, fold) in done:
                print(f"{feat} fold{fold} 已存在，跳过")
                continue
            res = run_one(feat, fold)
            row = dict(feat=feat, fold=fold, **res)
            append_row(row)
            done.add((feat, fold))
            print(f"{feat} fold{fold} | Acc {res['accuracy_pct']:.1f} | F1 {res['macro_f1_pct']:.1f} | "
                  f"ECE {res['ece_pct']:.2f} | ep {res['best_epoch']} | {res['train_min']:.1f} min | "
                  f"{res['peak_mem_mb']:.0f} MB")
    summarize()
    print("US8K 训练完成，折级结果:", CSV_PATH)
