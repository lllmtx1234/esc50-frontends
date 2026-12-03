# -*- coding: utf-8 -*-
"""
Consolidated stage: per-fold metrics, pooled Macro-F1/ECE, paired tests, three figures, SNR audit.
This stage collects the four things the report needs:
  1) 训练/验证学习曲线（每 epoch 记 train_loss/train_acc/val_loss/val_acc）
  2) 所有管线的 Macro-F1 与 ECE（10 bins）
  3) 逐折预测概率 + 混淆矩阵（配对检验可直接用）
  4) 扰动协议的实测数据（噪声类型、achieved SNR、RIR 参数）
另外自动出 4 张图：学习曲线、混淆矩阵（mel/MFCC）、逐类 F1 对比、鲁棒性（若鲁棒性结果在）

与五折评估阶段的协议完全一致，只加记录，不改任何超参：
  官方 5 折；训练折内划 80/20；每折 torch.manual_seed(42)；
  Adam lr=1e-3, batch=32, max_epoch=30, patience=5（早停看 val_loss）；
  标准化 mean/std 只用训练子集；无数据增强；测试折不参与训练/验证/调参。

用法（在仓库根目录运行）：
    python src/06_metrics_figures/final_metrics.py              # 全跑：mel-CNN + MFCC-CNN + LR + YAMNet-MLP
    python src/06_metrics_figures/final_metrics.py mel          # 只跑 mel-CNN（其余沿用已存结果）
    python src/06_metrics_figures/final_metrics.py mfcc         # 只跑 MFCC-CNN
    python src/06_metrics_figures/final_metrics.py report       # 不训练，只用已存 npz 重新汇总出表和图
    python src/06_metrics_figures/final_metrics.py --force      # 忽略已存结果，重跑

断点续跑：每折训练完立刻存 preds/curves/weights，中途 Ctrl+C 或断电，重跑会跳过已完成的折。
输出目录：<repo>/results/（可用环境变量 CPS_OUT 覆盖）
预计耗时（笔记本 CPU）：mel 约 1-1.5 h，MFCC 约 1-1.5 h，LR 约 10-20 min，YAMNet-MLP 约 10-20 min。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import os, sys, csv, json, time, argparse
import numpy as np
import pandas as pd

# ---------- 路径：只改这一行就能换机器 ----------
META = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")
FEAT_ROOT = os.path.join(BASE, "features")

HERE = os.path.dirname(os.path.abspath(__file__))
PRED_DIR = os.path.join(OUT, "preds")
CM_DIR = os.path.join(OUT, "confusion")
CURVE_DIR = os.path.join(OUT, "curves")
W_DIR = os.path.join(OUT, "weights")
FIG_DIR = os.path.join(OUT, "figs")
for d in (OUT, PRED_DIR, CURVE_DIR, W_DIR, FIG_DIR, CM_DIR):
    os.makedirs(d, exist_ok=True)

# ---------- 与五折评估完全一致的超参 ----------
BATCH, LR, MAX_EPOCH, PATIENCE, SEED = 32, 1e-3, 30, 5, 42
ECE_BINS = 10
SAFETY_KEYWORDS = ["alarm", "siren", "glass", "dog", "footstep", "cough"]

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

add_model_path()
from cnn import SmallCNN  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("训练设备:", device)

# ---------- 数据 ----------
meta = pd.read_csv(META)
cats = sorted(meta["category"].unique())
cat2idx = {c: i for i, c in enumerate(cats)}
meta["y"] = meta["category"].map(cat2idx)
N_CLASS = len(cats)
idx2cat = {i: c for c, i in cat2idx.items()}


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


class EmbedDS(Dataset):
    """把特征拉平成一维向量，给 MLP 用（YAMNet 1024 维）"""

    def __init__(self, feat_dir, df):
        self.dir, self.stems, self.labels = feat_dir, stems(df), df.y.tolist()

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        x = np.load(os.path.join(self.dir, self.stems[i] + ".npy")).ravel()
        return torch.tensor(x).float(), self.labels[i]


class MLPHead(nn.Module):
    def __init__(self, in_dim, n_class=50):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, n_class),
        )

    def forward(self, x):
        return self.net(x)


def split_fold(fold):
    """官方五折 + 训练池内 80/20 划验证（与五折评估同一句 sample，random_state=42）"""
    test_df = meta[meta.fold == fold].reset_index(drop=True)
    pool = meta[meta.fold != fold]
    tr_full = pool.sample(frac=0.8, random_state=SEED)
    val_df = pool.drop(tr_full.index).reset_index(drop=True)
    tr_df = tr_full.reset_index(drop=True)
    return tr_df, val_df, test_df


# ---------- 训练（CNN / MLP 共用一套循环，只是预处理不同） ----------
def _epoch_pass(model, loader, loss_fn, norm=None, train=False, opt=None):
    model.train() if train else model.eval()
    tot_loss, tot_correct, n = 0.0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if norm is not None:
                xb = (xb - norm[0]) / norm[1]
            if train:
                opt.zero_grad()
                logits = model(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                opt.step()
            else:
                logits = model(xb)
                loss = loss_fn(logits, yb)
            tot_loss += loss.item() * len(yb)
            tot_correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
    return tot_loss / max(n, 1), tot_correct / max(n, 1)


def fit_torch(model, train_loader, val_loader, norm=None):
    """返回 (每 epoch 记录 list, 最优 state_dict, best_epoch)。早停规则与五折评估相同。"""
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best_val, bad, best_state, best_epoch = 1e9, 0, None, 0
    hist = []
    for epoch in range(1, MAX_EPOCH + 1):
        tr_loss, tr_acc = _epoch_pass(model, train_loader, loss_fn, norm, train=True, opt=opt)
        va_loss, va_acc = _epoch_pass(model, val_loader, loss_fn, norm, train=False)
        hist.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                         val_loss=va_loss, val_acc=va_acc))
        if va_loss < best_val:
            best_val, bad, best_epoch = va_loss, 0, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    return hist, best_state, best_epoch


def predict(model, loader, norm=None):
    model.eval()
    labs, probs = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            if norm is not None:
                xb = (xb - norm[0]) / norm[1]
            probs.append(torch.softmax(model(xb), 1).cpu().numpy())
            labs.append(yb.cpu().numpy())
    return np.concatenate(labs), np.concatenate(probs)


# ---------- 指标 ----------
def macro_f1_and_per_class(labels, preds, k=None):
    k = k or N_CLASS
    rows, f1s = [], []
    for c in range(k):
        tp = float(((preds == c) & (labels == c)).sum())
        fp = float(((preds == c) & (labels != c)).sum())
        fn = float(((preds != c) & (labels == c)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        f1s.append(f1)
        rows.append(dict(category=idx2cat.get(c, str(c)), prec=prec, rec=rec, f1=f1,
                         tp=int(tp), support=int(tp + fn)))
    return float(np.mean(f1s)), rows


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


def confusion(labels, probs, k=None):
    k = k or N_CLASS
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(labels, probs.argmax(1)):
        cm[int(t), int(p)] += 1
    return cm


def top_confusions(cm, n=8):
    pairs = []
    for t in range(cm.shape[0]):
        for p in range(cm.shape[1]):
            if t != p and cm[t, p] > 0:
                pairs.append((int(cm[t, p]), idx2cat.get(t, t), idx2cat.get(p, p)))
    pairs.sort(key=lambda x: -x[0])
    return pairs[:n]


def paired_test(a, b, name_a, name_b, label):
    """逐折配对差值 + 双侧配对 t 检验（scipy 可用就用，没装就手算 t 并提示）"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    mean_d, sd_d = float(d.mean()), float(d.std(ddof=1))
    out = [f"  {label}: {name_a} - {name_b} = " + ", ".join(f"{x:+.3f}" for x in d) +
           f"; mean {mean_d:+.3f}, sd {sd_d:.3f}"]
    try:
        from scipy import stats
        t, p = stats.ttest_rel(a, b)
        out.append(f"  paired t({n - 1}) = {t:.3f}, p = {p:.4f} (two-sided, scipy)")
    except Exception:
        se = sd_d / np.sqrt(n) if sd_d > 0 else float("nan")
        t = mean_d / se if se == se and se > 0 else float("nan")
        out.append(f"  paired t({n - 1}) = {t:.3f} (手算，p 值请用 scipy 复核)")
    return out, mean_d, sd_d


# ---------- 单折任务 ----------
def run_cnn_fold(feat, fold, force=False):
    run = f"{feat}_cnn"
    npz = os.path.join(PRED_DIR, f"{run}_fold{fold}.npz")
    if os.path.isfile(npz) and not force:
        print(f"[{run}] fold{fold} 已存在，跳过训练（--force 可重跑）")
        return
    tr_df, val_df, test_df = split_fold(fold)
    feat_dir = os.path.join(FEAT_ROOT, feat)
    tr_loader = DataLoader(FeatureDS(feat_dir, tr_df), batch_size=BATCH, shuffle=True)
    va_loader = DataLoader(FeatureDS(feat_dir, val_df), batch_size=64)
    te_loader = DataLoader(FeatureDS(feat_dir, test_df), batch_size=64)
    allx = np.stack([np.load(os.path.join(feat_dir, s + ".npy")) for s in stems(tr_df)])
    mean, std = float(allx.mean()), float(allx.std()) + 1e-6
    torch.manual_seed(SEED)
    model = SmallCNN(N_CLASS).to(device)
    hist, best_state, best_epoch = fit_torch(model, tr_loader, va_loader, norm=(mean, std))
    model.load_state_dict(best_state)
    labels, probs = predict(model, te_loader, norm=(mean, std))
    acc = float((probs.argmax(1) == labels).mean())
    mf1, _ = macro_f1_and_per_class(labels, probs.argmax(1))
    ece = expected_calibration_error(labels, probs)
    print(f"[{run}] fold{fold} acc={acc * 100:.1f}%  macroF1={mf1 * 100:.1f}%  ECE={ece * 100:.2f}%  best_epoch={best_epoch}")
    _dump(run, fold, hist, best_state, labels, probs,
          dict(acc=acc, macro_f1=mf1, ece=ece, best_epoch=best_epoch, mean=mean, std=std))


def run_yamnet_fold(fold, force=False):
    run = "yamnet_mlp"
    npz = os.path.join(PRED_DIR, f"{run}_fold{fold}.npz")
    if os.path.isfile(npz) and not force:
        print(f"[{run}] fold{fold} 已存在，跳过训练")
        return
    feat_dir = os.path.join(FEAT_ROOT, "yamnet")
    tr_df, val_df, test_df = split_fold(fold)
    tr_loader = DataLoader(EmbedDS(feat_dir, tr_df), batch_size=BATCH, shuffle=True)
    va_loader = DataLoader(EmbedDS(feat_dir, val_df), batch_size=64)
    te_loader = DataLoader(EmbedDS(feat_dir, test_df), batch_size=64)
    in_dim = int(np.load(os.path.join(feat_dir, stems(test_df)[0] + ".npy")).ravel().shape[0])
    torch.manual_seed(SEED)
    model = MLPHead(in_dim, N_CLASS).to(device)
    hist, best_state, best_epoch = fit_torch(model, tr_loader, va_loader, norm=None)
    model.load_state_dict(best_state)
    labels, probs = predict(model, te_loader, norm=None)
    acc = float((probs.argmax(1) == labels).mean())
    mf1, _ = macro_f1_and_per_class(labels, probs.argmax(1))
    ece = expected_calibration_error(labels, probs)
    print(f"[{run}] fold{fold} acc={acc * 100:.1f}%  macroF1={mf1 * 100:.1f}%  ECE={ece * 100:.2f}%  best_epoch={best_epoch}")
    _dump(run, fold, hist, best_state, labels, probs,
          dict(acc=acc, macro_f1=mf1, ece=ece, best_epoch=best_epoch))


def run_lr_fold(feat, fold, force=False):
    run = f"lr_{feat}"
    npz = os.path.join(PRED_DIR, f"{run}_fold{fold}.npz")
    if os.path.isfile(npz) and not force:
        print(f"[{run}] fold{fold} 已存在，跳过")
        return
    from sklearn.linear_model import LogisticRegression
    tr_df, _, test_df = split_fold(fold)   # 与五折评估的 LR 一样：只用训练子集，不划验证
    d = os.path.join(FEAT_ROOT, feat)
    Xtr = np.stack([np.load(os.path.join(d, s + ".npy")).ravel() for s in stems(tr_df)])
    Xte = np.stack([np.load(os.path.join(d, s + ".npy")).ravel() for s in stems(test_df)])
    lr = LogisticRegression(max_iter=1000)
    lr.fit(Xtr, tr_df.y.values)
    probs = lr.predict_proba(Xte)
    labels = test_df.y.values
    acc = float((probs.argmax(1) == labels).mean())
    mf1, _ = macro_f1_and_per_class(labels, probs.argmax(1))
    ece = expected_calibration_error(labels, probs)
    print(f"[{run}] fold{fold} acc={acc * 100:.1f}%  macroF1={mf1 * 100:.1f}%  ECE={ece * 100:.2f}%")
    _dump(run, fold, [], None, labels, probs, dict(acc=acc, macro_f1=mf1, ece=ece, best_epoch=0),
          weights=False)


def _dump(run, fold, hist, state, labels, probs, summary, weights=True):
    np.savez_compressed(os.path.join(PRED_DIR, f"{run}_fold{fold}.npz"), lab=labels, prob=probs,
                        summary=json.dumps(summary))
    if hist:
        with open(os.path.join(CURVE_DIR, f"{run}_fold{fold}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
            w.writeheader()
            for r in hist:
                w.writerow(r)
    if weights and state is not None:
        torch.save(state, os.path.join(W_DIR, f"{run}_fold{fold}.pt"))


# ---------- 汇总 + 出图 ----------
RUNS = [("mel_cnn", "mel-CNN"), ("mfcc_cnn", "MFCC-CNN"),
        ("lr_mel", "LR(mel)"), ("lr_mfcc", "LR(MFCC)"), ("yamnet_mlp", "YAMNet+MLP")]


def load_run(run):
    labs, probs = [], []
    for k in range(1, 6):
        p = os.path.join(PRED_DIR, f"{run}_fold{k}.npz")
        if not os.path.isfile(p):
            return None, None
        z = np.load(p)
        labs.append(z["lab"])
        probs.append(z["prob"])
    return np.concatenate(labs), np.concatenate(probs)


def summarize():
    lines = ["=== 汇总（协议与五折评估相同，五折，测试折不参与任何选择）===", ""]
    per_fold = {}
    for run, nice in RUNS:
        labs, probs = load_run(run)
        if labs is None:
            lines.append(f"[{nice}] 缺折结果，未汇总（先跑对应部分）")
            continue
        K = probs.shape[1]
        accs, f1s, eces, best_eps = [], [], [], []
        rows_acc, rows_f1 = [], []
        for k in range(1, 6):
            z = np.load(os.path.join(PRED_DIR, f"{run}_fold{k}.npz"))
            s = json.loads(str(z["summary"]))
            a = float((z["prob"].argmax(1) == z["lab"]).mean())
            mf1, _ = macro_f1_and_per_class(z["lab"], z["prob"].argmax(1), K)
            accs.append(a)
            f1s.append(mf1)
            eces.append(expected_calibration_error(z["lab"], z["prob"]))
            best_eps.append(s.get("best_epoch", 0))
            rows_acc.append(f"{a * 100:.1f}")
            rows_f1.append(f"{mf1 * 100:.1f}")
        per_fold[run] = dict(acc=accs, f1=f1s)
        acc_all = float((probs.argmax(1) == labs).mean())
        mf1_all, rows = macro_f1_and_per_class(labs, probs.argmax(1), K)
        ece_all = expected_calibration_error(labs, probs)
        cm = confusion(labs, probs, K)
        np.save(os.path.join(CM_DIR, f"cm_{run}.npy"), cm)
        lines.append(f"--- {nice} ---")
        lines.append(f"  逐折准确率: {' '.join(rows_acc)}   （均值 {np.mean(accs) * 100:.1f}% ± {np.std(accs) * 100:.1f}%，总体标准差）")
        lines.append(f"  逐折 Macro-F1: {' '.join(rows_f1)}   （均值 {np.mean(f1s) * 100:.1f}%）")
        lines.append(f"  合并五折(2000条): Acc {acc_all * 100:.1f}%  Macro-F1 {mf1_all * 100:.1f}%  ECE {ece_all * 100:.2f}% ({ECE_BINS} bins)")
        lines.append(f"  best epoch（各折）: {best_eps}")
        lines.append("  最易混淆 Top5: " + "; ".join(f"{t}->{p}({c})" for c, t, p in top_confusions(cm, 5)))
        safety = [r for r in rows if any(kw in r["category"].lower() for kw in SAFETY_KEYWORDS)]
        if safety:
            lines.append("  安全相关类 F1: " + "; ".join(f"{r['category']} {r['f1'] * 100:.1f}" for r in safety))
        lines.append("")

    # 配对检验（同一折、同一测试折、同一设置，唯一变化是输入表征）
    if "mel_cnn" in per_fold and "mfcc_cnn" in per_fold:
        lines.append("=== 配对比较：MFCC-CNN vs mel-CNN（逐折配对）===")
        for key, label in (("acc", "准确率"), ("f1", "Macro-F1")):
            t_lines, mean_d, sd_d = paired_test(per_fold["mfcc_cnn"][key], per_fold["mel_cnn"][key],
                                                "MFCC", "mel", label)
            lines.extend(t_lines)
        lines.append("")
    with open(os.path.join(OUT, "metrics_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print("汇总已写入:", os.path.join(OUT, "metrics_summary.txt"))
    return per_fold


def make_figures():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("没有 matplotlib，跳过出图：", e)
        return
    # 1) 学习曲线 2x2：上行准确率，下行交叉熵损失；每折细线 + 逐轮 nanmean 粗线 ± 1sd 带
    def stack_curves(run, field):
        dfs = []
        for k in range(1, 6):
            p = os.path.join(CURVE_DIR, f"{run}_fold{k}.csv")
            if os.path.isfile(p):
                dfs.append(pd.read_csv(p))
        if not dfs:
            return None, None
        L = max(len(d) for d in dfs)
        M = np.full((len(dfs), L), np.nan)
        for i, d in enumerate(dfs):
            M[i, :len(d)] = d[field].values
        return np.arange(1, L + 1), M

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for col, (run, title) in enumerate([("mel_cnn", "log-mel"), ("mfcc_cnn", "MFCC")]):
        for row, (field, ylabel) in enumerate([("acc", "accuracy"), ("loss", "cross-entropy loss")]):
            ax = axes[row][col]
            x, M = stack_curves(run, f"train_{field}")
            if x is None:
                continue
            x, Mv = stack_curves(run, f"val_{field}")
            for i in range(M.shape[0]):
                ax.plot(x, M[i], color="tab:blue", alpha=0.2, lw=1)
                ax.plot(x, Mv[i], color="tab:red", alpha=0.2, lw=1)
            tr_mean, va_mean = np.nanmean(M, axis=0), np.nanmean(Mv, axis=0)
            ax.plot(x, tr_mean, color="tab:blue", lw=2, label=f"train {field} (mean)")
            ax.plot(x, va_mean, color="tab:red", lw=2, label=f"val {field} (mean)")
            for arr, color in ((M, "tab:blue"), (Mv, "tab:red")):
                sd = np.nanstd(arr, axis=0)
                ax.fill_between(x, np.nanmean(arr, axis=0) - sd, np.nanmean(arr, axis=0) + sd,
                                color=color, alpha=0.12, lw=0)
            ax.set_title(f"{title} CNN: {field}", fontsize=10)
            ax.set_xlabel("epoch")
            ax.set_ylabel(ylabel)
            if field == "acc":
                ax.set_ylim(0, 1)
            ax.grid(alpha=0.3)
            ax.legend(loc="lower right" if field == "acc" else "upper right", fontsize=8)
    fig.suptitle("Learning curves, official 5-fold (thin lines = individual folds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_learning_curves.png"), dpi=200)
    plt.close(fig)

    # 2) 混淆矩阵（两表征，对数色标）
    cm_files = [(f"{r}", f"{n}") for r, n in [("mel_cnn", "log-mel"), ("mfcc_cnn", "MFCC")]
                if os.path.isfile(os.path.join(CM_DIR, f"cm_{r}.npy"))]
    if cm_files:
        fig, axes = plt.subplots(1, len(cm_files), figsize=(6 * len(cm_files), 5.5))
        axes = np.atleast_1d(axes)
        for ax, (run, nice) in zip(axes, cm_files):
            cm = np.load(os.path.join(CM_DIR, f"cm_{run}.npy"))
            im = ax.imshow(np.log10(cm + 1), cmap="viridis")
            ax.set_title(f"{nice} CNN confusion (log10 count)", fontsize=9)
            ax.set_xlabel("predicted class index")
            ax.set_ylabel("true class index")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "fig2_confusion.png"), dpi=200)
        plt.close(fig)

    # 3) 逐类 F1：mel vs MFCC
    if all(os.path.isfile(os.path.join(PRED_DIR, f"{r}_fold{k}.npz")) for r in ("mel_cnn", "mfcc_cnn") for k in range(1, 6)):
        f1 = {}
        for run in ("mel_cnn", "mfcc_cnn"):
            labs, probs = load_run(run)
            _, rows = macro_f1_and_per_class(labs, probs.argmax(1), probs.shape[1])
            f1[run] = np.array([r["f1"] for r in rows])
            names = [r["category"] for r in rows]
        order = np.argsort(f1["mfcc_cnn"] - f1["mel_cnn"])
        fig, ax = plt.subplots(figsize=(12, 4.2))
        x = np.arange(len(order))
        ax.bar(x - 0.2, f1["mel_cnn"][order], width=0.4, label="log-mel", color="tab:blue")
        ax.bar(x + 0.2, f1["mfcc_cnn"][order], width=0.4, label="MFCC", color="tab:orange")
        ax.set_xticks(x)
        ax.set_xticklabels([names[i] for i in order], rotation=90, fontsize=6)
        ax.set_ylabel("per-class F1")
        ax.set_title("Per-class F1, sorted by MFCC - mel difference")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "fig3_per_class_f1.png"), dpi=200)
        plt.close(fig)
    print("图已输出到:", FIG_DIR)


# ---------- 扰动审计：给教授第 4 条（噪声来源 / achieved SNR / RIR） ----------
def perturb_audit():
    """用鲁棒性实验同一套代码重算 achieved SNR 与 RIR 参数，只看测试折（每折 40 clip）。"""
    txt = []
    try:
        import librosa
    except Exception:
        print("没有 librosa，跳过扰动审计")
        return
    SR, N_FFT, HOP, N_MELS, N_MFCC = 22050, 1024, 512, 128, 40

    def make_rir(length=int(0.4 * SR), decay=2.2, seed=42):
        rng = np.random.default_rng(seed)
        t = np.arange(length, dtype=np.float32) / SR
        rir = rng.standard_normal(length).astype(np.float32) * np.exp(-decay * t)
        rir /= float(np.sqrt((rir ** 2).sum()))
        return rir

    def add_gaussian_noise(wav, snr_db, seed=42):
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal(len(wav)).astype(np.float32)
        sig_pow = float((wav ** 2).mean())
        noise_pow = float((noise ** 2).mean()) + 1e-12
        scale = float(np.sqrt(sig_pow / (10.0 ** (snr_db / 10.0)) / noise_pow))
        return wav + noise * scale, noise * scale

    wav_dirs = [os.path.join(BASE, "ESC-50-master", "audio"), os.path.join(BASE, "audio")]
    wav_dir = next((d for d in wav_dirs if os.path.isdir(d)), None)
    if wav_dir is None:
        txt.append("未找到原始 wav 目录，无法实测 achieved SNR（可手填：噪声=高斯白噪声，按信号功率精确缩放）")
    else:
        RIR = make_rir()
        txt.append(f"RIR: 合成指数衰减房间脉冲响应, 长度 0.4 s ({len(RIR)} taps @ {SR} Hz), decay=2.2, seed=42, 单位能量归一化")
        txt.append(f"噪声: 高斯白噪声 np.random.default_rng(seed=42).standard_normal(len(wav)), 按 mean(sig^2)/10^(SNR/10) 精确缩放")
        # 抽样：每折测试折取前 8 个 clip 共 40 条，先把波形读进内存，避免每个 SNR 重复解码
        samples = []
        for fold in range(1, 6):
            for s in stems(meta[meta.fold == fold].reset_index(drop=True))[:8]:
                wav, _ = librosa.load(os.path.join(wav_dir, s + ".wav"), sr=SR, mono=True)
                samples.append(wav)
        for snr in (10, 0, -5):
            vals = []
            for wav in samples:
                _, noise = add_gaussian_noise(wav, snr)
                sig_pow = float((wav ** 2).mean())
                n_pow = float((noise ** 2).mean()) + 1e-12
                vals.append(10 * np.log10(sig_pow / n_pow))
            txt.append(f"achieved SNR @ target {snr:+d} dB: mean {np.mean(vals):.2f} dB, sd {np.std(vals):.2f} dB, n={len(vals)} (每折测试折抽 8 条)")
    with open(os.path.join(OUT, "perturb_audit.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(txt))
    print("\n".join(txt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="all",
                    choices=["all", "mel", "mfcc", "lr", "yamnet", "report", "perturb"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    w = args.what
    print("CNN 模型脚本位置:", os.path.join(REPO, "src", "02_model"))
    print("特征目录:", FEAT_ROOT)
    if w in ("all", "mel", "mfcc"):
        for feat in ([w] if w in ("mel", "mfcc") else ["mel", "mfcc"]):
            print(f"\n===== {feat.upper()} 五折开始（约 1-1.5 h）=====")
            for fold in range(1, 6):
                run_cnn_fold(feat, fold, args.force)
    if w in ("all", "lr"):
        print("\n===== 逻辑回归基线（mel / MFCC）=====")
        for feat in ("mel", "mfcc"):
            for fold in range(1, 6):
                run_lr_fold(feat, fold, args.force)
    if w in ("all", "yamnet"):
        print("\n===== YAMNet + MLP =====")
        for fold in range(1, 6):
            run_yamnet_fold(fold, args.force)
    if w in ("all", "report"):
        summarize()
        make_figures()
    if w in ("all", "perturb"):
        perturb_audit()
    print("\n全部完成。结果在:", OUT)


if __name__ == "__main__":
    main()
