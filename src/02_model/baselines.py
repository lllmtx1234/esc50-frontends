# -*- coding: utf-8 -*-
"""
Linear (LR) and frozen-YAMNet baselines under the same split and protocol.
Step: 单折下跑通三个结果（v2：加了每轮进度打印，防止误以为卡死）
  ① mel + CNN（昨天已跑过51.2%，今天顺手再确认）
  ② MFCC + CNN（同样的模型、同样的轮数、同样的早停）
  ③ 逻辑回归基线（简单模型对照）
所有超参数完全一样，只换输入特征——这就叫受控对比。

用法（在仓库根目录运行）：
    cd <repo-root>
    python baselines.py

跑的时候终端会每隔一会儿打印一行，例如：
    [mel + CNN] epoch 1/30 val_loss=4.02 best=4.02 bad=0
这就说明在正常训练，别按 Ctrl+C。
预计总耗时 20-40 分钟（CPU），可以挂着去忙别的。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import os, numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
add_model_path()
from cnn import SmallCNN
META = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")
FOLD = 1
BATCH, LR, MAX_EPOCH, PATIENCE = 32, 1e-3, 30, 5

torch.manual_seed(42)  # 固定种子，保证可复现
print("PyTorch 线程数:", torch.get_num_threads(), "| 是否检测到GPU:", torch.cuda.is_available())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("训练设备:", device)

meta = pd.read_csv(META)
cats = sorted(meta["category"].unique())
cat2idx = {c: i for i, c in enumerate(cats)}
meta["y"] = meta["category"].map(cat2idx)

pool = meta[meta.fold != FOLD]
tr_df = pool.sample(frac=0.8, random_state=42)
val_df = pool.drop(tr_df.index)
tr_df = tr_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = meta[meta.fold == FOLD].reset_index(drop=True)

def stems(df): return df["filename"].str.replace(".wav", "", regex=False).tolist()

class FeatureDS(Dataset):
    def __init__(self, feat_dir, df):
        self.dir, self.stems, self.labels = feat_dir, stems(df), df.y.tolist()
    def __len__(self): return len(self.stems)
    def __getitem__(self, i):
        x = np.load(os.path.join(self.dir, self.stems[i] + ".npy"))
        return torch.tensor(x).float().unsqueeze(0), self.labels[i]

def run_cnn(feat_dir, name):
    train_loader = DataLoader(FeatureDS(feat_dir, tr_df), batch_size=BATCH, shuffle=True)
    val_loader   = DataLoader(FeatureDS(feat_dir, val_df), batch_size=64)
    test_loader  = DataLoader(FeatureDS(feat_dir, test_df), batch_size=64)
    # 归一化：用全部训练集统计均值方差
    allx = np.stack([np.load(os.path.join(feat_dir, s + ".npy")) for s in stems(tr_df)])
    mean = float(allx.mean()); std = float(allx.std()) + 1e-6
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
        print(f"[{name}] epoch {epoch}/{MAX_EPOCH} val_loss={vloss:.4f} best={best_val:.4f} bad={bad}")
    model.load_state_dict(best_state)
    model.eval(); correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            correct += (model((xb - mean) / std).argmax(1) == yb).sum().item(); total += len(yb)
    print(f"[{name}] 测试准确率: {correct/total*100:.1f}%")
    return correct / total

def run_lr():
    from sklearn.linear_model import LogisticRegression
    # 逻辑回归用 flatten 后的 mel 特征（基线对照）
    Xtr = np.stack([np.load(os.path.join(BASE, "features/mel", s + ".npy")).ravel() for s in stems(tr_df)])
    Xte = np.stack([np.load(os.path.join(BASE, "features/mel", s + ".npy")).ravel() for s in stems(test_df)])
    lr = LogisticRegression(max_iter=1000, multi_class="multinomial")
    lr.fit(Xtr, tr_df.y.values)
    acc = lr.score(Xte, test_df.y.values)
    print(f"[逻辑回归基线] 测试准确率: {acc*100:.1f}%")

if __name__ == "__main__":
    run_cnn(os.path.join(BASE, "features", "mel"), "mel + CNN")
    run_cnn(os.path.join(BASE, "features", "mfcc"), "MFCC + CNN")
    run_lr()
    print("完成。三个单折结果都有了。")
