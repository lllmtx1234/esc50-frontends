# -*- coding: utf-8 -*-
"""
R2 补充 · 可学习线性投影 128 -> 40（linproj-40，多种子五折）。

对照定位（与 dimmatch 同属 40 维线性压缩族）：
  mel-40      手工先验线性投影（mel 滤波器组）
  pca-mel-40 无监督线性投影（PCA，训练子集帧上拟合）
  mfcc-40     截断 DCT 线性投影
  linproj-40  监督线性投影：1x1 卷积把 128 频带线性组合到 40，与 CNN 联合训练

注意口径：1x1 卷积在频带（通道）维做线性组合，等价一个可学习 128x40 线性
映射矩阵，与 PCA / DCT / mel 同属线性族；它不是新的可学习前端架构。

协议与 dimmatch_cnn.py 完全一致：seeds [42, 1, 2]；Adam 1e-3；batch 32；
≤30 epoch；早停 patience 5；训练池 80/20 划验证（random_state=seed）；
标准化 mean/std 只用训练子集（在原始 mel-128 上计算）；测试折不参与训练、
验证或调参；无增强。

折级指标落盘 results/learnproj_per_fold.csv；断点续跑，已完成的
(seed, feat, fold) 自动跳过。

用法（仓库根目录，先设好 CPS_BASE）：
    python src/03_fivefold/learnproj_cnn.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, OUT, add_model_path, BATCH, LR, MAX_EPOCH, PATIENCE  # noqa: E402
import os, time, csv
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score

add_model_path()
from cnn import ProjCNN  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("训练设备:", device)

META = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")
SEEDS = [42, 1, 2]
FEAT = "linproj40"
FOLDS = list(range(1, 6))
ECE_BINS = 10
MEL128_DIR = os.path.join(BASE, "features", "mel")

CSV_PATH = os.path.join(str(OUT), "learnproj_per_fold.csv")
FIELDS = ["seed", "feat", "fold", "accuracy_pct", "macro_f1_pct", "ece_pct",
          "best_epoch", "train_min", "peak_mem_mb"]

meta = pd.read_csv(META)
cats = sorted(meta["category"].unique())
cat2idx = {c: i for i, c in enumerate(cats)}
meta["y"] = meta["category"].map(cat2idx)
N_CLASS = len(cats)


def stems(df):
    return df["filename"].str.replace(".wav", "", regex=False).tolist()


def load_npy(stem):
    p = os.path.join(MEL128_DIR, stem + ".npy")
    try:
        return np.load(p)
    except Exception as e:
        raise RuntimeError(
            f"特征文件损坏或为空: {p}（{type(e).__name__}: {e}）。"
            f"请先运行 src/07_stage3/scan_bad_features.py 定位，再重跑特征生成脚本重建。"
        ) from e


class StaticDS(Dataset):
    def __init__(self, df):
        self.stems, self.labels = stems(df), df.y.tolist()

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        x = load_npy(self.stems[i])
        return torch.tensor(x).float().unsqueeze(0), self.labels[i]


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


def split_fold(fold, seed):
    test_df = meta[meta.fold == fold].reset_index(drop=True)
    pool = meta[meta.fold != fold]
    tr_full = pool.sample(frac=0.8, random_state=seed)
    val_df = pool.drop(tr_full.index).reset_index(drop=True)
    tr_df = tr_full.reset_index(drop=True)
    return tr_df, val_df, test_df


def run_one(fold, seed):
    tr_df, val_df, test_df = split_fold(fold, seed)
    tr_loader = DataLoader(StaticDS(tr_df), batch_size=BATCH, shuffle=True)
    va_loader = DataLoader(StaticDS(val_df), batch_size=64)
    te_loader = DataLoader(StaticDS(test_df), batch_size=64)
    allx = np.stack([load_npy(s) for s in stems(tr_df)])
    mean, std = float(allx.mean()), float(allx.std()) + 1e-6

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    torch.manual_seed(seed)
    model = ProjCNN(N_CLASS).to(device)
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
    return set(zip(old["seed"], old["feat"], old["fold"]))


def append_row(row):
    new = not os.path.isfile(CSV_PATH)
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def summarize():
    if not os.path.isfile(CSV_PATH):
        return
    df = pd.read_csv(CSV_PATH)
    s = df[df.feat == FEAT]
    if not len(s):
        return
    print(f"\n===== 可学习线性投影汇总 =====")
    print(f"[{FEAT}] 折数 {len(s)} | Acc {s.accuracy_pct.mean():.1f} ± {s.accuracy_pct.std(ddof=1):.1f} | "
          f"F1 {s.macro_f1_pct.mean():.1f} ± {s.macro_f1_pct.std(ddof=1):.1f} | "
          f"ECE {s.ece_pct.mean():.2f} | 训练 {s.train_min.mean():.1f} min/折")


if __name__ == "__main__":
    done = load_done()
    total = len(SEEDS) * len(FOLDS)
    print(f"可学习投影开始：{len(SEEDS)} 种子 × {len(FOLDS)} 折 = {total} 折；已完成 {len(done)} 折。")
    for seed in SEEDS:
        for fold in FOLDS:
            if (seed, FEAT, fold) in done:
                print(f"seed {seed} {FEAT} fold{fold} 已存在，跳过")
                continue
            res = run_one(fold, seed)
            row = dict(seed=seed, feat=FEAT, fold=fold, **res)
            append_row(row)
            done.add((seed, FEAT, fold))
            print(f"seed {seed} {FEAT} fold{fold} | Acc {res['accuracy_pct']:.1f} | "
                  f"F1 {res['macro_f1_pct']:.1f} | ECE {res['ece_pct']:.2f} | "
                  f"ep {res['best_epoch']} | {res['train_min']:.1f} min | "
                  f"{res['peak_mem_mb']:.0f} MB")
    summarize()
    print("可学习投影训练完成，折级结果:", CSV_PATH)
