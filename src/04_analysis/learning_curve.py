# -*- coding: utf-8 -*-
"""
Learning curves at 10/25/50/100% of the training pool (train vs validation).
Step: 学习曲线实验（预先指定比例）
  mel + CNN、MFCC + CNN 各跑 4 个训练数据比例：10%、25%、50%、100%
  每个比例 × 5 折，共 2×4×5 = 40 次训练
规则与五折评估阶段完全一致：训练折内划 20% 验证、早停 5 轮、测试折不碰、种子固定。
唯一变化：训练数据按预先写死的比例缩减（验证集和测试折保持不变），
所以曲线语义是「训练量 vs 测试准确率」。
输出：每个特征 × 每个比例的每折准确率 + 五折均值±标准差，自动保存到 run_learning_curve.txt
用法：
    cd <repo-root>
    python learning_curve.py
预计总耗时 3-5 小时（CPU）：10%/25% 子集训练很快，100% 两组五折约等于五折 CNN 的耗时。
一致性校验：100% 比例应复现五折评估的结果（mel 51.6%±3.1%，MFCC 55.1%±3.6%）。
建议挂机（睡觉/上课时跑），别按 Ctrl+C。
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
BATCH, LR, MAX_EPOCH, PATIENCE = 32, 1e-3, 30, 5

# 预先指定的 4 个训练数据比例（写死，不做命令行参数，符合"预先指定"要求）
FRACTIONS = [0.10, 0.25, 0.50, 1.00]
FNAMES = {0.10: "10%", 0.25: "25%", 0.50: "50%", 1.00: "100%"}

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

def run_cnn_fold(feat_dir, fraction, fold, log):
    """固定验证集与测试折，只缩减训练数据到 fraction。"""
    test_df = meta[meta.fold == fold].reset_index(drop=True)
    pool = meta[meta.fold != fold]
    tr_full = pool.sample(frac=0.8, random_state=42)          # 与五折评估完全相同的训练池
    val_df = pool.drop(tr_full.index).reset_index(drop=True)   # 验证集固定不变
    tr_df = tr_full.sample(frac=fraction, random_state=42)     # 只缩训练量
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
        line = f"[{FNAMES[fraction]}][{os.path.basename(feat_dir)}] fold{fold} epoch {epoch}/{MAX_EPOCH} val_loss={vloss:.4f} best={best_val:.4f} bad={bad}"
        print(line); log.append(line)
    model.load_state_dict(best_state)
    model.eval(); correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            correct += (model((xb - mean) / std).argmax(1) == yb).sum().item(); total += len(yb)
    acc = correct / total
    line = f"[{FNAMES[fraction]}][{os.path.basename(feat_dir)}] fold{fold} 测试准确率: {acc*100:.1f}%"
    print(line); log.append(line)
    return acc

if __name__ == "__main__":
    print("学习曲线开始。比例: " + " / ".join(FNAMES[f] for f in FRACTIONS) +
          "（预先指定）。预计 3-5 小时（CPU），别按 Ctrl+C。")
    log = []
    for feat in ["mel", "mfcc"]:
        for fraction in FRACTIONS:
            accs = []
            for fold in range(1, 6):
                accs.append(run_cnn_fold(os.path.join(BASE, "features", feat), fraction, fold, log))
            line = f"[{feat} + CNN {FNAMES[fraction]}] 五折准确率: " + " ".join(f"{a*100:.1f}%" for a in accs)
            print(line); log.append(line)
            line = f"[{feat} + CNN {FNAMES[fraction]}] 五折均值±标准差: {np.mean(accs)*100:.1f}% ± {np.std(accs)*100:.1f}%"
            print(line); log.append(line)
    line = "完成。学习曲线数据已生成（10%/25%/50%/100%）。"
    print(line); log.append(line)
    out = os.path.join(OUT, "run_learning_curve.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print("结果已自动保存到:", out)
