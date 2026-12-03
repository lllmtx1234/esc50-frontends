# -*- coding: utf-8 -*-
"""
Robustness sweep for the log-mel CNN: white noise at three SNRs and a fixed synthetic RIR.
Step: 噪声 / 混响鲁棒性实验
  在测试折音频上叠加预先写死的高斯噪声（SNR = 10、0、-5 dB 三档）
  再做一组固定参数混响（固定 seed 合成的指数衰减房间脉冲响应，fft 卷积）
  梅尔 CNN 和 MFCC CNN 用完全相同的偏移强度，各跑一遍五折测试集
规则与五折评估阶段完全一致：训练折内划 20% 验证、早停 5 轮、测试折不碰、种子固定；
  噪声 / 混响只加在测试集，训练数据永远干净；SNR 档位实验前定死。
基准：干净测试集用 .npy 特征测（与五折评估完全一致），偏移测试集用同参数从 wav 重提特征。
一致性校验：干净基线应接近五折基线（mel 51.6%±3.1%、MFCC 55.1%±3.6%），偏差超过 2pp 会打印警告。
输出：每个特征 × 每个条件的每折准确率 + 五折均值±标准差 + 相对干净的掉分 ΔAcc，
  自动保存到 run_robustness_mel.txt
用法：
    cd <repo-root>
    python robustness_mel.py
预计总耗时 3-5 小时（CPU）：mel/MFCC 各 5 折完整训练（约等于五折 CNN 的耗时）
  + 测试折 4 种偏移共 8000 次特征提取。
建议挂机（睡觉/上课时跑），别按 Ctrl+C。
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

def featurize(wav):
    """与特征缓存同参数：log-mel(128,216) 和 MFCC(40,216)"""
    mel = librosa.feature.melspectrogram(y=wav, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    logmel = librosa.power_to_db(mel, ref=np.max)
    mfcc = librosa.feature.mfcc(S=mel, sr=SR, n_mfcc=N_MFCC)
    return logmel.astype(np.float32), mfcc.astype(np.float32)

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
        line = f"[{os.path.basename(feat_dir)}] fold{fold} epoch {epoch}/{MAX_EPOCH} val_loss={vloss:.4f} best={best_val:.4f} bad={bad}"
        print(line); log.append(line)
    model.load_state_dict(best_state)
    model.eval()
    return model, mean, std, test_df

def predict(feats, labels, model, mean, std):
    correct, total = 0, 0
    with torch.no_grad():
        for i in range(0, len(labels), 64):
            xb = torch.tensor(feats[i:i+64]).float().unsqueeze(1).to(device)
            yb = torch.tensor(labels[i:i+64]).to(device)
            correct += (model((xb - mean) / std).argmax(1) == yb).sum().item(); total += len(yb)
    return correct / total

def eval_condition(model, mean, std, test_df, feat, condition):
    """condition = (name, kind, param)。clean 用 .npy 特征；noise/rir 从 wav 重提特征。"""
    name, kind, param = condition
    xs, ys = [], []
    for s, y in zip(stems(test_df), test_df.y.tolist()):
        if kind == "clean":
            x = np.load(os.path.join(BASE, "features", feat, s + ".npy"))
        else:
            wav = load_wav(s)
            if kind == "noise":
                wav = add_gaussian_noise(wav, param, seed=42)
            elif kind == "rir":
                wav = fftconvolve(wav, RIR, mode="full")[:len(wav)].astype(np.float32)
            mel, mfcc = featurize(wav)
            x = mel if feat == "mel" else mfcc
        xs.append(x); ys.append(y)
    return predict(xs, ys, model, mean, std)

if __name__ == "__main__":
    print('噪声/混响鲁棒性开始。偏移条件（预先写死）: clean, SNR 10/0/-5 dB, 固定 RIR。')
    print('噪声只加在测试集，训练数据永远干净。预计 3-5 小时（CPU），别按 Ctrl+C。')
    log = []
    results = {}
    for feat in ["mel", "mfcc"]:
        feat_dir = os.path.join(BASE, "features", feat)
        results[feat] = {name: [] for name, _, _ in CONDITIONS}
        for fold in range(1, 6):
            model, mean, std, test_df = train_cnn_fold(feat_dir, fold, log)
            for condition in CONDITIONS:
                acc = eval_condition(model, mean, std, test_df, feat, condition)
                line = f"[{feat}][{condition[0]}] fold{fold} 测试准确率: {acc*100:.1f}%"
                print(line); log.append(line)
                results[feat][condition[0]].append(acc)
        for name, _, _ in CONDITIONS:
            accs = results[feat][name]
            line = f"[{feat} + CNN {name}] 五折均值±标准差: {np.mean(accs)*100:.1f}% ± {np.std(accs)*100:.1f}%"
            print(line); log.append(line)
    # 一致性校验 + ΔAcc 汇总
    for feat, baseline_acc in [("mel", 51.6), ("mfcc", 55.1)]:
        base = float(np.mean(results[feat]["clean"]))
        if abs(base * 100 - baseline_acc) > 2.0:
            line = (f"[警告] {feat} 干净基线 {base*100:.1f}% 与五折基线 ({baseline_acc}%) 偏差超过 2pp，"
                    f'说明偏移特征提取参数可能和 .npy 不一致，请检查 featurize()。')
            print(line); log.append(line)
        for name, _, _ in CONDITIONS[1:]:
            acc = float(np.mean(results[feat][name]))
            line = f"[{feat} + CNN] {name} ΔAcc vs clean: {(acc-base)*100:+.1f} pp (clean {base*100:.1f}% -> {acc*100:.1f}%)"
            print(line); log.append(line)
    line = "完成。"
    print(line); log.append(line)
    out = os.path.join(OUT, "run_robustness_mel.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    print("结果已自动保存到:", out)