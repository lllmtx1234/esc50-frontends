# -*- coding: utf-8 -*-
"""
Single-fold training loop with early stopping on validation loss.
Step: 训练 + 验证循环（单折跑通）
大白话：让模型真正开始"做题-对答案-订正"，学完后用考卷测一次成绩。
规矩：
  - 训练集(1280条)里再切20%(320条)当验证集，用来决定要不要停
  - 测试集(400条)全程不参与，只在最后算一次成绩
  - 早停：验证集损失连续5轮不下降就停

用法：
    python src/02_model/train_fold.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import os, numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
add_model_path()
from cnn import SmallCNN
FEAT_DIR = os.path.join(BASE, "features", "mel")     # 先用mel跑通
META = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")
FOLD = 1

class FeatureDS(Dataset):
    def __init__(self, stems, labels):
        self.stems, self.labels = stems, labels
    def __len__(self): return len(self.stems)
    def __getitem__(self, i):
        x = np.load(os.path.join(FEAT_DIR, self.stems[i] + ".npy"))
        return torch.tensor(x).float().unsqueeze(0), self.labels[i]

meta = pd.read_csv(META)
cats = sorted(meta["category"].unique())
cat2idx = {c:i for i,c in enumerate(cats)}
meta["y"] = meta["category"].map(cat2idx)

train_all = meta[meta.fold != FOLD]
test_df   = meta[meta.fold == FOLD]

# 训练集里再切20%做验证集
val_df = train_all.sample(frac=0.2, random_state=42)
tr_df  = train_all.drop(val_df.index)

def stems(df): return df["filename"].str.replace(".wav","",regex=False).tolist()

train_loader = DataLoader(FeatureDS(stems(tr_df),  tr_df.y.tolist()),  batch_size=32, shuffle=True)
val_loader   = DataLoader(FeatureDS(stems(val_df),  val_df.y.tolist()),  batch_size=64)
test_loader  = DataLoader(FeatureDS(stems(test_df), test_df.y.tolist()), batch_size=64)

# 用训练集统计均值方差做归一化
mean = np.mean([np.load(os.path.join(FEAT_DIR, s+".npy")) for s in stems(tr_df)])
std  = np.std([np.load(os.path.join(FEAT_DIR, s+".npy")) for s in stems(tr_df)]) + 1e-6

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("训练设备:", device)
model = SmallCNN(50).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

best_val, bad, best_state = 1e9, 0, None
for epoch in range(1, 31):
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        xb = (xb - mean) / std
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward(); opt.step()
    # 验证集
    model.eval(); vloss, n = 0, 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            xb = (xb - mean) / std
            vloss += loss_fn(model(xb), yb).item() * len(yb); n += len(yb)
    vloss /= n
    print(f"轮次 {epoch:2d} | 验证损失 {vloss:.4f}")
    if vloss < best_val:
        best_val, bad, best_state = vloss, 0, {k:v.clone() for k,v in model.state_dict().items()}
    else:
        bad += 1
        if bad >= 5:
            print(f"验证损失连续5轮不降，早停于第{epoch}轮"); break

# 加载最好的模型，测一次考卷
model.load_state_dict(best_state)
model.eval(); correct, total = 0, 0
with torch.no_grad():
    for xb, yb in test_loader:
        xb, yb = xb.to(device), yb.to(device)
        xb = (xb - mean) / std
        pred = model(xb).argmax(1)
        correct += (pred == yb).sum().item(); total += len(yb)
print(f"测试集准确率: {correct/total*100:.1f}%  ({correct}/{total})")
print("完成。单折训练跑通了。")
