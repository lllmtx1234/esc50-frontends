# -*- coding: utf-8 -*-
"""
Same robustness sweep for the MFCC CNN (identical perturbations and seeds).
噪声 / 混响鲁棒性实验 —— 只跑 MFCC + CNN
  背景：原版 run_robustness_mel.txt 中 mel 偏移结果有效（npy 与重提特征逐位一致），
        MFCC 偏移结果作废——原版 featurize() 用 mfcc(S=mel)，与特征缓存
        用的 mfcc(y=wav, n_mels=128, htk=False, norm='ortho', lifter=0) 不是同一管线，
        导致偏移 MFCC 与训练特征不同域，全崩到 ~5% 是伪结果。
        已用探针脚本在 5 个文件上逐位复现 .npy（误差 0.000）。
  本版：
    - 只跑 MFCC 五折（mel 结果已确认有效，不再重跑）
    - featurize 的 MFCC 用与特征缓存完全一致的调用（见 self-check）
    - 启动自检：正式训练前重提 5 个 clip 的 MFCC 与 .npy 对比，不一致直接中止
    - 训练/偏移协议与五折评估完全一致：五折、训练折内 20% 分层验证、
      早停 5、seed 42、测试折不碰、噪声/混响只加测试集
  用法（终端先进入脚本所在文件夹）：
      cd <repo-root>
      python robustness_mfcc.py
  预计总耗时 2-3 小时（CPU，只 MFCC 五折训练 + 偏移特征提取）。建议挂机跑，别按 Ctrl+C。
  输出：自动保存 run_robustness_mfcc.txt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import os, sys, numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import librosa
from scipy.signal import fftconvolve

add_model_path()
from cnn import SmallCNN
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("训练设备:", device)
META = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")
# ESC-50 原始 wav 的候选位置，找不到时改这里
WAV_DIR_CANDIDATES = [
    os.path.join(BASE, "ESC-50-master", "audio"),
    os.path.join(BASE, "audio"),
]
BATCH, LR, MAX_EPOCH, PATIENCE = 32, 1e-3, 30, 5
SR = 22050
N_FFT, HOP, N_MELS, N_MFCC = 1024, 512, 128, 40

# 偏移条件（预先写死）：干净 + 三档高斯噪声 + 固定 RIR 混响
CONDITIONS = [("clean", "clean", 0),
              ("snr10dB", "noise", 10),
              ("snr0dB", "noise", 0),
              ("snr-5dB", "noise", -5),
              ("rir", "rir", 0)]

# 固定 RIR：固定 seed 合成的指数衰减房间脉冲响应（0.4 秒），任何机器上完全相同
def make_rir(length=int(0.4 * SR), decay=2.2, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float32) / SR
    rir = rng.standard_normal(length).astype(np.float32) * np.exp(-decay * t)
    rir /= float(np.sqrt((rir ** 2).sum()))
    return rir

RIR = make_rir()

def add_gaussian_noise(wav, snr_db, seed):
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(len(wav)).astype(np.float32)
    sig_pow = float((wav ** 2).mean())
    noise_pow = float((noise ** 2).mean()) + 1e-12
    scale = float(np.sqrt(sig_pow / (10.0 ** (snr_db / 10.0)) / noise_pow))
    return wav + noise * scale

meta = pd.read_csv(META)
cats = sorted(meta["category"].unique())
cat2idx = {c: i for i, c in enumerate(cats)}
meta["y"] = meta["category"].map(cat2idx)

def stems(df): return df["filename"].str.replace(".wav", "", regex=False).tolist()

def find_wav_dir():
    for d in WAV_DIR_CANDIDATES:
        if os.path.isdir(d):
            return d
    raise SystemExit('没找到 ESC-50 音频目录。请打开脚本把 WAV_DIR_CANDIDATES 改成你机器上 wav 所在路径（通常是 ...\\ESC-50-master\\audio）。')

WAV_DIR = find_wav_dir()
print("音频目录:", WAV_DIR)

_wav_cache = {}
def load_wav(stem):
    if stem not in _wav_cache:
        _wav_cache[stem], _ = librosa.load(os.path.join(WAV_DIR, stem + ".wav"), sr=SR, mono=True)
    return _wav_cache[stem]

def featurize_mfcc(wav):
    """MFCC 提取 —— 与特征缓存完全一致的调用（探针逐位验证过）：
       mfcc(y=wav, sr, n_fft=1024, hop_length=512, n_mels=128, n_mfcc=40,
            htk=False, norm='ortho', lifter=0)"""
    return librosa.feature.mfcc(
        y=wav, sr=SR, n_fft=N_FFT, hop_length=HOP,
        n_mels=N_MELS, n_mfcc=N_MFCC, htk=False, norm="ortho", lifter=0
    ).astype(np.float32)

def self_check(n_check=5):
    """启动自检：重提前 n_check 个 clip 的 MFCC 与 .npy 对比 mean/std，
       任一项相对误差 > 5% 立即中止，防止管线不一致白跑数小时。"""
    print("启动自检：验证 MFCC 重提特征与缓存 .npy 是否同域（前 %d 个文件）..." % n_check)
    ok = True
    for _, row in meta.head(n_check).iterrows():
        stem = row["filename"].replace(".wav", "")
        a = np.load(os.path.join(BASE, "features", "mfcc", stem + ".npy"))
        b = featurize_mfcc(load_wav(stem))
        if a.shape != b.shape:
            print("  [FAIL] %s 形状不一致 npy=%s re=%s" % (stem, a.shape, b.shape))
            ok = False
            continue
        e_mean = abs(float(a.mean()) - float(b.mean())) / (abs(float(b.mean())) + 1e-6)
        e_std = abs(float(a.std()) - float(b.std())) / (abs(float(b.std())) + 1e-6)
        flag = "OK " if max(e_mean, e_std) <= 0.05 else "FAIL"
        if flag == "FAIL":
            ok = False
        print("  [%s] %-28s npy mean=%9.2f std=%9.2f | re mean=%9.2f std=%9.2f"
              % (flag, stem[:28], a.mean(), a.std(), b.mean(), b.std()))
    if not ok:
        print("自检失败：MFCC 重提特征与 .npy 不一致，请检查 librosa 版本或 featurize_mfcc()，中止运行。")
        sys.exit(1)
    print("自检通过：MFCC 管线与缓存 .npy 一致，可以放心跑。")
    return True

class FeatureDS(Dataset):
    def __init__(self, feat_dir, df):
        self.dir, self.stems, self.labels = feat_dir, stems(df), df.y.tolist()
    def __len__(self): return len(self.stems)
    def __getitem__(self, i):
        x = np.load(os.path.join(self.dir, self.stems[i] + ".npy"))
        return torch.tensor(x).float().unsqueeze(0), self.labels[i]

def train_cnn_fold(feat_dir, fold, log):
    """与五折评估完全相同的训练协议，返回模型、训练池标准化参数、测试折元数据。"""
    test_df = meta[meta.fold == fold].reset_index(drop=True)
    pool = meta[meta.fold != fold]
    tr_full = pool.sample(frac=0.8, random_state=42)
    val_df = pool.drop(tr_full.index).reset_index(drop=True)
    tr_df = tr_full.reset_index(drop=True)
    train_loader = DataLoader(FeatureDS(feat_dir, tr_df), batch_size=BATCH, shuffle=True)
    val_loader   = DataLoader(FeatureDS(feat_dir, val_df), batch_size=64)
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
        line = f"[mfcc] fold{fold} epoch {epoch}/{MAX_EPOCH} val_loss={vloss:.4f} best={best_val:.4f} bad={bad}"
        print(line); log.append(line)
    model.load_state_dict(best_state)
    model.eval()
    return model, mean, std, test_df

def predict(feats, labels, model, mean, std):
    correct, total = 0, 0
    feats = np.stack(feats).astype(np.float32)  # 一次性转数组，避免逐 list 转 tensor 的慢警告
    with torch.no_grad():
        for i in range(0, len(labels), 64):
            xb = torch.tensor(feats[i:i+64]).float().unsqueeze(1).to(device)
            yb = torch.tensor(labels[i:i+64]).to(device)
            correct += (model((xb - mean) / std).argmax(1) == yb).sum().item(); total += len(yb)
    return correct / total

def eval_condition(model, mean, std, test_df, condition):
    """condition = (name, kind, param)。clean 用 .npy 特征；noise/rir 从 wav 重提特征。"""
    name, kind, param = condition
    xs, ys = [], []
    for s, y in zip(stems(test_df), test_df.y.tolist()):
        if kind == "clean":
            x = np.load(os.path.join(BASE, "features", "mfcc", s + ".npy"))
        else:
            wav = load_wav(s)
            if kind == "noise":
                wav = add_gaussian_noise(wav, param, seed=42)
            elif kind == "rir":
                wav = fftconvolve(wav, RIR, mode="full")[:len(wav)].astype(np.float32)
            x = featurize_mfcc(wav)
        xs.append(x); ys.append(y)
    return predict(xs, ys, model, mean, std)

if __name__ == "__main__":
    print('MFCC 鲁棒性开始：只跑 MFCC + CNN 五折（mel 结果已有效，不再重跑）。')
    print('偏移条件（预先写死）: clean, SNR 10/0/-5 dB, 固定 RIR。噪声/混响只加测试集，训练永远干净。')
    self_check()
    log = []
    feat_dir = os.path.join(BASE, "features", "mfcc")
    results = {name: [] for name, _, _ in CONDITIONS}
    for fold in range(1, 6):
        model, mean, std, test_df = train_cnn_fold(feat_dir, fold, log)
        for condition in CONDITIONS:
            acc = eval_condition(model, mean, std, test_df, condition)
            line = f"[mfcc][{condition[0]}] fold{fold} 测试准确率: {acc*100:.1f}%"
            print(line); log.append(line)
            results[condition[0]].append(acc)
    for name, _, _ in CONDITIONS:
        accs = results[name]
        line = f"[mfcc + CNN {name}] 五折均值±标准差: {np.mean(accs)*100:.1f}% ± {np.std(accs)*100:.1f}%"
        print(line); log.append(line)
    base = float(np.mean(results["clean"]))
    if abs(base * 100 - 55.1) > 2.0:
        line = (f"[警告] MFCC 干净基线 {base*100:.1f}% 与五折基线 (55.1%) 偏差超过 2pp，请检查训练协议。")
        print(line); log.append(line)
    for name, _, _ in CONDITIONS[1:]:
        acc = float(np.mean(results[name]))
        line = f"[mfcc + CNN] {name} ΔAcc vs clean: {(acc-base)*100:+.1f} pp (clean {base*100:.1f}% -> {acc*100:.1f}%)"
        print(line); log.append(line)
    line = "MFCC 鲁棒性实验完成。"
    print(line); log.append(line)
    out = os.path.join(OUT, "run_robustness_mfcc.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print("结果已自动保存到:", out)