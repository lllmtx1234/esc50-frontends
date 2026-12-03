# -*- coding: utf-8 -*-
"""
Official five-fold evaluation of the log-mel and MFCC CNNs.
Step: 完整五折交叉验证（CNN 部分 + 逻辑回归基线）
  mel + CNN、MFCC + CNN 各跑官方 5 折
  逻辑回归基线（mel 特征）也跑 5 折
规则与五折评估阶段完全一样：训练折内划 20% 验证、早停 5 轮、测试折不碰、种子固定。
输出：每折测试准确率 + 五折均值±标准差，自动保存到 run_fivefold_cnn.txt

用法（在仓库根目录运行）：
    cd <repo-root>
    python fivefold_cnn.py
预计总耗时 2-3 小时（CPU），建议挂机（睡觉/上课时跑），别按 Ctrl+C。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import os, time, numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
add_model_path()
from cnn import SmallCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("训练设备:", device)
META = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")
BATCH, LR, MAX_EPOCH, PATIENCE = 32, 1e-3, 30, 5

meta = pd.read_csv(META)
cats = sorted(meta["category"].unique())
cat2idx = {c: i for i, c in enumerate(cats)}
meta["y"] = meta["category"].map(cat2idx)

def stems(df): return df["filename"].str.replace(".wav", "", regex=False).tolist()

class FeatureDS(Dataset):
    def __init__(self, feat_dir, df):
        self.dir, self.stems, self.labels = feat_dir, stems(df), df.y.tolist()
    def __len__(self): return len(self.stems)
    def __getitem__(self, i):
        x = np.load(os.path.join(self.dir, self.stems[i] + ".npy"))
        return torch.tensor(x).float().unsqueeze(0), self.labels[i]

def run_cnn_fold(feat_dir, fold, log):
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    test_df = meta[meta.fold == fold].reset_index(drop=True)
    pool = meta[meta.fold != fold]
    tr_df = pool.sample(frac=0.8, random_state=42)
    val_df = pool.drop(tr_df.index).reset_index(drop=True)
    tr_df = tr_df.reset_index(drop=True)
    train_loader = DataLoader(FeatureDS(feat_dir, tr_df), batch_size=BATCH, shuffle=True)
    val_loader   = DataLoader(FeatureDS(feat_dir, val_df), batch_size=64)
    test_loader  = DataLoader(FeatureDS(feat_dir, test_df), batch_size=64)
    allx = np.stack([np.load(os.path.join(feat_dir, s + ".npy")) for s in stems(tr_df)])
    mean = float(allx.mean()); std = float(allx.std()) + 1e-6
    torch.manual_seed(42)  # 每折固定同一种子，保证可复现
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
    model.eval(); correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            correct += (model((xb - mean) / std).argmax(1) == yb).sum().item(); total += len(yb)
    acc = correct / total
    line = f"fold{fold} 测试准确率: {acc*100:.1f}%"
    print(line); log.append(line)
    elapsed = (time.perf_counter() - t0) / 60.0
    peak_mb = (torch.cuda.max_memory_allocated() / 1024 ** 2) if device.type == "cuda" else 0.0
    timing = f"fold{fold} 耗时 {elapsed:.1f} 分钟 | 峰值显存 {peak_mb:.0f} MB"
    print(timing); log.append(timing)
    return acc

def run_lr_fold(fold, log):
    from sklearn.linear_model import LogisticRegression
    test_df = meta[meta.fold == fold].reset_index(drop=True)
    pool = meta[meta.fold != fold]
    tr_df = pool.sample(frac=0.8, random_state=42)
    tr_df = tr_df.reset_index(drop=True)
    Xtr = np.stack([np.load(os.path.join(BASE, "features/mel", s + ".npy")).ravel() for s in stems(tr_df)])
    Xte = np.stack([np.load(os.path.join(BASE, "features/mel", s + ".npy")).ravel() for s in stems(test_df)])
    lr = LogisticRegression(max_iter=1000)  # 新版 sklearn 默认就是 multinomial，无需再写
    lr.fit(Xtr, tr_df.y.values)
    acc = lr.score(Xte, test_df.y.values)
    line = f"LR fold{fold} 测试准确率: {acc*100:.1f}%"
    print(line); log.append(line)
    return acc

if __name__ == "__main__":
    print("五折评估开始。预计 2-3 小时（CPU），每折都会打印 epoch 进度，请勿中断。")
    log = []
    for name, feat in [("mel + CNN", "mel"), ("MFCC + CNN", "mfcc")]:
        accs = []
        for fold in range(1, 6):
            accs.append(run_cnn_fold(os.path.join(BASE, "features", feat), fold, log))
        line = f"[{name}] 五折准确率: " + " ".join(f"{a*100:.1f}%" for a in accs)
        print(line); log.append(line)
        line = f"[{name}] 五折均值±标准差: {np.mean(accs)*100:.1f}% ± {np.std(accs)*100:.1f}%"
        print(line); log.append(line)
    lr_accs = []
    for fold in range(1, 6):
        lr_accs.append(run_lr_fold(fold, log))
    line = "[逻辑回归(mel)] 五折均值±标准差: " + f"{np.mean(lr_accs)*100:.1f}% ± {np.std(lr_accs)*100:.1f}%"
    print(line); log.append(line)
    line = "完成。"
    print(line); log.append(line)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_fivefold_cnn.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print("结果已自动保存到:", out)
