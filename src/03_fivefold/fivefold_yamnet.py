# -*- coding: utf-8 -*-
"""
Official five-fold evaluation of the frozen-YAMNet + MLP baseline.
Step: YAMNet 迁移学习基线（五折）+ 逻辑回归(MFCC) 五折
  YAMNet 主体冻结，只用它提取的 1024 维嵌入向量训练一个小 MLP 分类头（迁移学习）
  同样：官方5折、训练折内划20%验证、早停5轮、测试折不碰、种子固定42
  逻辑回归(MFCC) 也补跑五折（LR(mel) 已在五折阶段跑过，这里是 MFCC 版）

用法（在仓库根目录运行）：
    cd <repo-root>
    python fivefold_yamnet.py
预计总耗时 30-60 分钟（CPU）。跑完自动生成 run_fivefold_yamnet.txt。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import os, numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("训练设备:", device)
META = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")
BATCH, LR, MAX_EPOCH, PATIENCE = 32, 1e-3, 30, 5

# ---- 先检查 YAMNet 特征是否齐全 ----
YAM_DIR = os.path.join(BASE, "features", "yamnet")
n_yam = len(os.listdir(YAM_DIR)) if os.path.isdir(YAM_DIR) else 0
print("yamnet 特征数量:", n_yam, "（应为 2000）")
if n_yam < 2000:
    print("错误：YAMNet 特征不齐全。请先运行 build_yamnet.py 提取，再跑本脚本。")
    raise SystemExit(1)

meta = pd.read_csv(META)
cats = sorted(meta["category"].unique())
cat2idx = {c: i for i, c in enumerate(cats)}
meta["y"] = meta["category"].map(cat2idx)

def stems(df): return df["filename"].str.replace(".wav", "", regex=False).tolist()

class EmbedDS(Dataset):
    """加载 (1024,) 或 (128,216)/(40,216) 特征，展平成向量给 MLP/逻辑回归用"""
    def __init__(self, feat_dir, df):
        self.dir, self.stems, self.labels = feat_dir, stems(df), df.y.tolist()
    def __len__(self): return len(self.stems)
    def __getitem__(self, i):
        x = np.load(os.path.join(self.dir, self.stems[i] + ".npy")).ravel()
        return torch.tensor(x).float(), self.labels[i]

class MLPHead(nn.Module):
    """1024维嵌入 -> 小分类头（YAMNet 冻结，只训练这一层）"""
    def __init__(self, in_dim, n_class=50):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, n_class),
        )
    def forward(self, x):
        return self.net(x)

def run_yamnet_fold(fold, log):
    test_df = meta[meta.fold == fold].reset_index(drop=True)
    pool = meta[meta.fold != fold]
    tr_df = pool.sample(frac=0.8, random_state=42)
    val_df = pool.drop(tr_df.index).reset_index(drop=True)
    tr_df = tr_df.reset_index(drop=True)
    train_loader = DataLoader(EmbedDS(YAM_DIR, tr_df), batch_size=BATCH, shuffle=True)
    val_loader   = DataLoader(EmbedDS(YAM_DIR, val_df), batch_size=64)
    test_loader  = DataLoader(EmbedDS(YAM_DIR, test_df), batch_size=64)
    torch.manual_seed(42)
    model = MLPHead(1024).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    best_val, bad, best_state = 1e9, 0, None
    for epoch in range(1, MAX_EPOCH + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward(); opt.step()
        model.eval(); vloss, n = 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                vloss += loss_fn(model(xb), yb).item() * len(yb); n += len(yb)
        vloss /= n
        if vloss < best_val:
            best_val, bad, best_state = vloss, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE: break
        line = f"YAMNet fold{fold} epoch {epoch}/{MAX_EPOCH} val_loss={vloss:.4f} best={best_val:.4f} bad={bad}"
        print(line); log.append(line)
    model.load_state_dict(best_state)
    model.eval(); correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(device), yb.to(device)
            correct += (model(xb).argmax(1) == yb).sum().item(); total += len(yb)
    acc = correct / total
    line = f"YAMNet fold{fold} 测试准确率: {acc*100:.1f}%"
    print(line); log.append(line)
    return acc

def run_lr_fold(feat, fold, log):
    from sklearn.linear_model import LogisticRegression
    test_df = meta[meta.fold == fold].reset_index(drop=True)
    pool = meta[meta.fold != fold]
    tr_df = pool.sample(frac=0.8, random_state=42)
    tr_df = tr_df.reset_index(drop=True)
    d = os.path.join(BASE, "features", feat)
    Xtr = np.stack([np.load(os.path.join(d, s + ".npy")).ravel() for s in stems(tr_df)])
    Xte = np.stack([np.load(os.path.join(d, s + ".npy")).ravel() for s in stems(test_df)])
    lr = LogisticRegression(max_iter=1000)
    lr.fit(Xtr, tr_df.y.values)
    acc = lr.score(Xte, test_df.y.values)
    line = f"LR({feat}) fold{fold} 测试准确率: {acc*100:.1f}%"
    print(line); log.append(line)
    return acc

if __name__ == "__main__":
    print("YAMNet 迁移五折 + 逻辑回归(MFCC) 五折开始。约 30-60 分钟，请勿中断。")
    log = []
    y_accs = []
    for fold in range(1, 6):
        y_accs.append(run_yamnet_fold(fold, log))
    line = "[YAMNet + MLP] 五折准确率: " + " ".join(f"{a*100:.1f}%" for a in y_accs)
    print(line); log.append(line)
    line = f"[YAMNet + MLP] 五折均值±标准差: {np.mean(y_accs)*100:.1f}% ± {np.std(y_accs)*100:.1f}%"
    print(line); log.append(line)
    lr_accs = []
    for fold in range(1, 6):
        lr_accs.append(run_lr_fold("mfcc", fold, log))
    line = "[逻辑回归(MFCC)] 五折均值±标准差: " + f"{np.mean(lr_accs)*100:.1f}% ± {np.std(lr_accs)*100:.1f}%"
    print(line); log.append(line)
    line = "完成。"
    print(line); log.append(line)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_fivefold_yamnet.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print("结果已自动保存到:", out)

