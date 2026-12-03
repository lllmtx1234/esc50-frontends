# -*- coding: utf-8 -*-
"""
Stage 4 · 容量 × 维度标度律扫描（加宽模型 WideCNN × mel-40 / mel-128）。

目的：检验“最优频带数是否随模型容量右移”。现有 383k SmallCNN 的 40/128
结果已在 dimmatch / multiseed 表中，本脚本只新跑加宽版 WideCNN（约 1.50M
参数），与小模型同协议对比，不重复训练小模型。

协议（与 dimcurve_cnn.py 完全一致，不得静默改动）：
  seeds [42, 1, 2] × 官方五折；Adam 1e-3；batch 32；≤30 epoch；早停 patience 5；
  训练池 80/20 划验证（random_state=seed）；标准化 mean/std 只用训练子集；
  测试折不参与训练、验证或调参；无增强。

特征目录（离线缓存，复用现有）：
  mel40  -> features/mel40  (40, 216)
  mel128 -> features/mel     (128, 216)

折级指标落盘 results/capacity_per_fold.csv；断点续跑，已完成的
(seed, model, feat, fold) 自动跳过。

用法（仓库根目录）：
    # 冒烟：先跑一折测峰值显存与单折耗时（4GB 卡先确认不 OOM）
    python src/07_stage3/capacity_sweep_cnn.py --smoke
    # 完整扫描：WideCNN × 2 档特征 × 3 种子 × 5 折 = 30 折
    python src/07_stage3/capacity_sweep_cnn.py
"""
import sys
import os
import time
import csv
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, OUT, add_model_path, BATCH, LR, MAX_EPOCH, PATIENCE  # noqa: E402
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score

add_model_path()
from cnn import build_model  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("训练设备:", device)

META = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")
SEEDS = [42, 1, 2]
FEAT_DIRS = {
    "mel40": os.path.join(BASE, "features", "mel40"),
    "mel128": os.path.join(BASE, "features", "mel"),
}
# small 的 40/128 已有结果，不在此重复训练；这里只列新跑的容量档。
MODELS = ["wide"]
FOLDS = list(range(1, 6))
ECE_BINS = 10

CSV_PATH = os.path.join(str(OUT), "capacity_per_fold.csv")
FIELDS = ["seed", "model", "feat", "fold", "accuracy_pct", "macro_f1_pct",
          "ece_pct", "best_epoch", "train_min", "peak_mem_mb"]

meta = pd.read_csv(META)
cats = sorted(meta["category"].unique())
cat2idx = {c: i for i, c in enumerate(cats)}
meta["y"] = meta["category"].map(cat2idx)
N_CLASS = len(cats)


def stems(df):
    return df["filename"].str.replace(".wav", "", regex=False).tolist()


def load_npy(feat_dir, stem):
    p = os.path.join(feat_dir, stem + ".npy")
    try:
        return np.load(p)
    except Exception as e:
        raise RuntimeError(
            f"特征文件损坏或为空: {p}（{type(e).__name__}: {e}）。"
            f"请先运行 src/07_stage3/scan_bad_features.py 定位，再重跑特征生成脚本重建。"
        ) from e


class StaticDS(Dataset):
    def __init__(self, feat_dir, df):
        self.dir, self.stems, self.labels = feat_dir, stems(df), df.y.tolist()

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        x = load_npy(self.dir, self.stems[i])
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


def run_one(model_name, feat, fold, seed):
    feat_dir = FEAT_DIRS[feat]
    if not os.path.isdir(feat_dir):
        raise FileNotFoundError(
            f"特征目录不存在: {feat_dir}。请先跑对应离线特征生成脚本。"
        )
    tr_df, val_df, test_df = split_fold(fold, seed)
    tr_loader = DataLoader(StaticDS(feat_dir, tr_df), batch_size=BATCH, shuffle=True)
    va_loader = DataLoader(StaticDS(feat_dir, val_df), batch_size=64)
    te_loader = DataLoader(StaticDS(feat_dir, test_df), batch_size=64)
    allx = np.stack([load_npy(feat_dir, s) for s in stems(tr_df)])
    mean, std = float(allx.mean()), float(allx.std()) + 1e-6

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    torch.manual_seed(seed)
    model = build_model(model_name, N_CLASS).to(device)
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
    return set(zip(old["seed"], old["model"], old["feat"], old["fold"]))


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
    print("\n===== 容量 × 维度扫描汇总 =====")
    for model_name in MODELS:
        for feat in FEAT_DIRS:
            s = df[(df.model == model_name) & (df.feat == feat)]
            if not len(s):
                continue
            print(f"[{model_name} {feat}] 折数 {len(s)} | "
                  f"Acc {s.accuracy_pct.mean():.1f} ± {s.accuracy_pct.std(ddof=1):.1f} | "
                  f"F1 {s.macro_f1_pct.mean():.1f} ± {s.macro_f1_pct.std(ddof=1):.1f} | "
                  f"训练 {s.train_min.mean():.1f} min/折 | "
                  f"峰值 {s.peak_mem_mb.mean():.0f} MB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="只跑 wide/mel40/fold1/seed42 一折，测显存与单折耗时")
    args = parser.parse_args()

    if args.smoke:
        plan = [(42, "wide", "mel40", 1)]
    else:
        plan = [(seed, m, f, fold)
                for seed in SEEDS for m in MODELS for f in FEAT_DIRS for fold in FOLDS]

    done = load_done()
    total = len(plan)
    print(f"容量扫描开始：{total} 折；已完成 {len(done)} 折。")
    for seed, model_name, feat, fold in plan:
        if (seed, model_name, feat, fold) in done:
            print(f"seed {seed} {model_name} {feat} fold{fold} 已存在，跳过")
            continue
        res = run_one(model_name, feat, fold, seed)
        row = dict(seed=seed, model=model_name, feat=feat, fold=fold, **res)
        append_row(row)
        done.add((seed, model_name, feat, fold))
        print(f"seed {seed} {model_name} {feat} fold{fold} | Acc {res['accuracy_pct']:.1f} | "
              f"F1 {res['macro_f1_pct']:.1f} | ECE {res['ece_pct']:.2f} | "
              f"ep {res['best_epoch']} | {res['train_min']:.1f} min | "
              f"{res['peak_mem_mb']:.0f} MB")
    summarize()
    print("容量扫描完成，折级结果:", CSV_PATH)


if __name__ == "__main__":
    main()
