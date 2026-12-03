# -*- coding: utf-8 -*-
"""
R5 鲁棒性条件扩展 · 完整 SNR 曲线（mel / MFCC 各五折）。

在现有 clean + SNR 10/0/-5 dB + 固定 RIR 基础上，补全 20、5、-10、-20 dB 四档，
连成从干净到崩溃的完整噪声曲线；RIR 条件保留。噪声/混响只加测试集，训练数据保持干净。

管线（与特征缓存逐位一致，启动自检核对）：
  mel  : melspectrogram(n_fft=1024, hop=512, n_mels=128) -> power_to_db(ref=np.max)
  mfcc : mfcc(y, n_mels=128, n_mfcc=40, htk=False, norm='ortho', lifter=0)

协议与五折评估完全一致：官方五折；训练池 80/20 划验证（random_state=42）；
torch.manual_seed(42)；Adam 1e-3；batch 32；≤30 epoch；早停 patience 5；
标准化 mean/std 只用训练子集；测试折不参与训练/验证/调参。

为 R6 校准扩展预留产物（一次训练，两边复用，避免重跑）：
  results/weights/rob_{feat}_fold{k}.pt        最优 state_dict + mean/std
  results/preds/rob_{feat}_fold{k}_clean.npz  测试折 clean 的 lab / softmax prob
  results/preds/rob_{feat}_fold{k}_val.npz    验证折 lab / prob（温度缩放拟合用）

折级 Acc 落盘 results/robustness_snr_per_fold.csv；汇总到 robustness_snr_sweep.txt。
断点续跑：权重已存则加载跳过训练；CSV 已有的 (feat, condition, fold) 跳过推理。

用法（仓库根目录，先设好 CPS_BASE）：
    python src/05_perturbation/robustness_snr_sweep.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, OUT, add_model_path  # noqa: E402
import os, csv, numpy as np, pandas as pd, torch, torch.nn as nn, librosa
from torch.utils.data import Dataset, DataLoader
from scipy.signal import fftconvolve

add_model_path()
from cnn import SmallCNN  # noqa: E402

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("训练设备:", device)

META = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")
WAV_DIR_CANDIDATES = [os.path.join(BASE, "ESC-50-master", "audio"), os.path.join(BASE, "audio")]
PRED_DIR = os.path.join(OUT, "preds")
W_DIR = os.path.join(OUT, "weights")
os.makedirs(PRED_DIR, exist_ok=True)
os.makedirs(W_DIR, exist_ok=True)

BATCH, LR, MAX_EPOCH, PATIENCE, SEED = 32, 1e-3, 30, 5, 42
SR, N_FFT, HOP, N_MELS, N_MFCC = 22050, 1024, 512, 128, 40

# 完整条件：clean + 7 档高斯噪声 + 固定 RIR
CONDITIONS = [
    ("clean", "clean", 0),
    ("snr20dB", "noise", 20),
    ("snr10dB", "noise", 10),
    ("snr5dB", "noise", 5),
    ("snr0dB", "noise", 0),
    ("snr-5dB", "noise", -5),
    ("snr-10dB", "noise", -10),
    ("snr-20dB", "noise", -20),
    ("rir", "rir", 0),
]
FEATS = ["mel", "mfcc"]
BASELINE_CLEAN = {"mel": 51.6, "mfcc": 55.1}

CSV_PATH = os.path.join(str(OUT), "robustness_snr_per_fold.csv")
FIELDS = ["feat", "condition", "fold", "accuracy_pct"]


def make_rir(length=int(0.4 * SR), decay=2.2, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(length, dtype=np.float32) / SR
    rir = rng.standard_normal(length).astype(np.float32) * np.exp(-decay * t)
    rir /= float(np.sqrt((rir ** 2).sum()))
    return rir


RIR = make_rir()


def add_gaussian_noise(wav, snr_db, seed=42):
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
N_CLASS = len(cats)


def stems(df):
    return df["filename"].str.replace(".wav", "", regex=False).tolist()


def find_wav_dir():
    for d in WAV_DIR_CANDIDATES:
        if os.path.isdir(d):
            return d
    raise SystemExit("没找到 ESC-50 音频目录，请检查 CPS_BASE 或 WAV_DIR_CANDIDATES。")


WAV_DIR = find_wav_dir()
print("音频目录:", WAV_DIR)

_wav_cache = {}


def load_wav(stem):
    if stem not in _wav_cache:
        _wav_cache[stem], _ = librosa.load(os.path.join(WAV_DIR, stem + ".wav"), sr=SR, mono=True)
    return _wav_cache[stem]


def featurize_mel(wav):
    mel = librosa.feature.melspectrogram(y=wav, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def featurize_mfcc(wav):
    return librosa.feature.mfcc(
        y=wav, sr=SR, n_fft=N_FFT, hop_length=HOP,
        n_mels=N_MELS, n_mfcc=N_MFCC, htk=False, norm="ortho", lifter=0
    ).astype(np.float32)


FEAT_FN = {"mel": featurize_mel, "mfcc": featurize_mfcc}


def self_check(n_check=5):
    """重提前 n_check 个 clip 与缓存 .npy 对比 mean/std，相对误差 >5% 中止。"""
    print(f"启动自检：核对 mel / MFCC 重提特征与缓存 .npy（前 {n_check} 个文件）...")
    ok = True
    for _, row in meta.head(n_check).iterrows():
        stem = row["filename"].replace(".wav", "")
        wav = load_wav(stem)
        for feat in FEATS:
            a = np.load(os.path.join(BASE, "features", feat, stem + ".npy"))
            b = FEAT_FN[feat](wav)
            if a.shape != b.shape:
                print(f"  [FAIL] {feat} {stem} 形状不一致 npy={a.shape} re={b.shape}")
                ok = False
                continue
            e_mean = abs(float(a.mean()) - float(b.mean())) / (abs(float(b.mean())) + 1e-6)
            e_std = abs(float(a.std()) - float(b.std())) / (abs(float(b.std())) + 1e-6)
            flag = "OK " if max(e_mean, e_std) <= 0.05 else "FAIL"
            if flag == "FAIL":
                ok = False
            print(f"  [{flag}] {feat:5s} {stem[:24]:24s} npy mean={a.mean():9.2f} std={a.std():9.2f} | "
                  f"re mean={b.mean():9.2f} std={b.std():9.2f}")
    if not ok:
        print("自检失败：重提特征与 .npy 不同域，请检查 librosa 版本或 featurize 管线，中止运行。")
        sys.exit(1)
    print("自检通过：两套管线均与缓存 .npy 一致。")


class FeatureDS(Dataset):
    def __init__(self, feat_dir, df):
        self.dir, self.stems, self.labels = feat_dir, stems(df), df.y.tolist()

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        x = np.load(os.path.join(self.dir, self.stems[i] + ".npy"))
        return torch.tensor(x).float().unsqueeze(0), self.labels[i]


def split_fold(fold):
    test_df = meta[meta.fold == fold].reset_index(drop=True)
    pool = meta[meta.fold != fold]
    tr_full = pool.sample(frac=0.8, random_state=SEED)
    val_df = pool.drop(tr_full.index).reset_index(drop=True)
    tr_df = tr_full.reset_index(drop=True)
    return tr_df, val_df, test_df


def train_or_load(feat, fold, log):
    """训练（或加载已存权重），返回 model, mean, std, val_df, test_df。同时存验证集概率。"""
    feat_dir = os.path.join(BASE, "features", feat)
    tr_df, val_df, test_df = split_fold(fold)
    wpt = os.path.join(W_DIR, f"rob_{feat}_fold{fold}.pt")
    val_npz = os.path.join(PRED_DIR, f"rob_{feat}_fold{fold}_val.npz")

    allx = np.stack([np.load(os.path.join(feat_dir, s + ".npy")) for s in stems(tr_df)])
    mean, std = float(allx.mean()), float(allx.std()) + 1e-6

    model = SmallCNN(N_CLASS).to(device)
    if os.path.isfile(wpt):
        ckpt = torch.load(wpt, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        mean, std = float(ckpt["mean"]), float(ckpt["std"])
        print(f"[{feat}] fold{fold} 加载已存权重")
    else:
        train_loader = DataLoader(FeatureDS(feat_dir, tr_df), batch_size=BATCH, shuffle=True)
        val_loader = DataLoader(FeatureDS(feat_dir, val_df), batch_size=64)
        torch.manual_seed(SEED)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        loss_fn = nn.CrossEntropyLoss()
        best_val, bad, best_state, best_epoch = 1e9, 0, None, 0
        for epoch in range(1, MAX_EPOCH + 1):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                xb = (xb - mean) / std
                opt.zero_grad()
                loss_fn(model(xb), yb).backward(); opt.step()
            model.eval(); vloss, n = 0.0, 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    vloss += loss_fn(model((xb - mean) / std), yb).item() * len(yb); n += len(yb)
            vloss /= n
            if vloss < best_val:
                best_val, bad, best_state, best_epoch = vloss, 0, \
                    {k: v.clone() for k, v in model.state_dict().items()}, epoch
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
            log.append(f"[{feat}] fold{fold} epoch {epoch}/{MAX_EPOCH} val_loss={vloss:.4f} "
                       f"best={best_val:.4f} bad={bad}")
        model.load_state_dict(best_state)
        torch.save({"state_dict": best_state, "mean": mean, "std": std, "fold": fold}, wpt)

    model.eval()
    # 验证集概率（温度缩放拟合用，R6）
    if not os.path.isfile(val_npz):
        val_loader = DataLoader(FeatureDS(feat_dir, val_df), batch_size=64)
        vlabs, vprobs = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                vprobs.append(torch.softmax(model((xb - mean) / std), 1).cpu().numpy())
                vlabs.append(yb.numpy())
        np.savez_compressed(val_npz, lab=np.concatenate(vlabs), prob=np.concatenate(vprobs))
    return model, mean, std, val_df, test_df


def eval_condition(model, mean, std, test_df, feat, condition):
    """返回 (acc, probs_or_None)；clean 回传概率供落盘，扰动条件只回 acc。"""
    name, kind, param = condition
    xs, ys = [], []
    for s, y in zip(stems(test_df), test_df.y.tolist()):
        if kind == "clean":
            x = np.load(os.path.join(BASE, "features", feat, s + ".npy"))
        else:
            wav = load_wav(s)
            if kind == "noise":
                wav = add_gaussian_noise(wav, param, seed=SEED)
            elif kind == "rir":
                wav = fftconvolve(wav, RIR, mode="full")[:len(wav)].astype(np.float32)
            x = FEAT_FN[feat](wav)
        xs.append(x); ys.append(y)
    feats_arr = np.stack(xs).astype(np.float32)
    ys = np.array(ys)
    probs = []
    with torch.no_grad():
        for i in range(0, len(ys), 64):
            xb = torch.tensor(feats_arr[i:i+64]).float().unsqueeze(1).to(device)
            probs.append(torch.softmax(model((xb - mean) / std), 1).cpu().numpy())
    probs = np.concatenate(probs)
    acc = float((probs.argmax(1) == ys).mean()) * 100.0
    return acc, probs, ys


def load_done():
    if not os.path.isfile(CSV_PATH):
        return set()
    old = pd.read_csv(CSV_PATH)
    return set(zip(old["feat"], old["condition"], old["fold"]))


def append_row(row):
    new = not os.path.isfile(CSV_PATH)
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    self_check()
    log = []
    done = load_done()
    results = {feat: {name: [] for name, _, _ in CONDITIONS} for feat in FEATS}

    for feat in FEATS:
        for fold in range(1, 6):
            model, mean, std, val_df, test_df = train_or_load(feat, fold, log)
            clean_npz = os.path.join(PRED_DIR, f"rob_{feat}_fold{fold}_clean.npz")
            for condition in CONDITIONS:
                name, kind, _ = condition
                if (feat, name, fold) in done:
                    continue
                acc, probs, ys = eval_condition(model, mean, std, test_df, feat, condition)
                append_row(dict(feat=feat, condition=name, fold=fold, accuracy_pct=round(acc, 2)))
                done.add((feat, name, fold))
                if kind == "clean" and not os.path.isfile(clean_npz):
                    np.savez_compressed(clean_npz, lab=ys, prob=probs)
                results[feat][name].append(acc)
                log.append(f"[{feat}][{name}] fold{fold} 测试准确率: {acc*100:.1f}%")
                print(f"[{feat}][{name}] fold{fold}: {acc*100:.1f}%")

    # 从 CSV 汇总（含历史已完成条件）
    full = pd.read_csv(CSV_PATH)
    lines = ["R5 完整 SNR 鲁棒性扫描（mel / MFCC，五折均值±总体 SD）", ""]
    for feat in FEATS:
        lines.append(f"== {feat} ==")
        for name, kind, _ in CONDITIONS:
            sub = full[(full.feat == feat) & (full.condition == name)].sort_values("fold")
            if not len(sub):
                continue
            accs = sub.accuracy_pct.to_numpy()
            lines.append(f"  {name:10s} {accs.mean():.1f}% ± {np.std(accs):.1f}%  (n={len(accs)})")
        clean = full[(full.feat == feat) & (full.condition == "clean")].accuracy_pct.mean()
        for name, kind, _ in CONDITIONS[1:]:
            sub = full[(full.feat == feat) & (full.condition == name)]
            if len(sub):
                acc = sub.accuracy_pct.mean()
                lines.append(f"  ΔAcc {name:10s} {acc-clean:+.1f} pp (clean {clean:.1f}% -> {acc:.1f}%)")
        if abs(clean - BASELINE_CLEAN[feat]) > 2.0:
            lines.append(f"  [警告] {feat} clean {clean:.1f}% 与基线 {BASELINE_CLEAN[feat]}% 偏差超 2pp，查特征管线。")
        lines.append("")

    lines.append("口径备注：噪声按每条音频自身功率定标，generator seed=42 固定；同一声学 realization 跨 SNR 档只变幅度；")
    lines.append("噪声/RIR 仅作用于测试集，训练保持干净；SD 为五折总体口径（除以 n）。")

    out_txt = os.path.join(str(OUT), "robustness_snr_sweep.txt")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print("折级结果:", CSV_PATH)
    print("汇总:", out_txt)


if __name__ == "__main__":
    main()
