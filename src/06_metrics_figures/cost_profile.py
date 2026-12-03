# -*- coding: utf-8 -*-
"""
R7 计算成本补全 · 参数量 / MFLOPs / 特征提取延迟 / 端到端延迟 / 训练时间与显存。

已有（论文表 cost）：参数量 383,410；MFLOPs（mel 2,070 vs MFCC 647）；CNN 卷积+全连接
CPU 推理延迟（13.5 vs 4.1 ms/clip）。本脚本补齐：
  - 特征提取 wall-clock（librosa 加载 + 前端变换，batch1，CPU）
  - 端到端延迟 = 特征提取 + CNN 前向（batch1，CPU）
  - 训练时间 train_min、峰值显存 peak_mem_mb（从多种子折级 CSV 汇总均值±SD）

模型前向延迟与权重取值无关，实例化随机初始化模型计时即可；不加载训练权重。
MFLOPs 沿用既有测量（卷积/全连接算子计数），本机不依赖 thop 等第三方库。

前置：multiseed_per_fold.csv 已存在（ESC-50 多种子折级训练记录）。
用法（仓库根目录）：
    python src/06_metrics_figures/cost_profile.py
"""
import sys, time, os, csv
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, OUT, add_model_path  # noqa: E402
import numpy as np
import pandas as pd
import torch
import librosa

add_model_path()
from cnn import SmallCNN, count_params  # noqa: E402

META = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")
WAV_DIR_CANDIDATES = [os.path.join(BASE, "ESC-50-master", "audio"), os.path.join(BASE, "audio")]
PER_FOLD_CSV = os.path.join(str(OUT), "multiseed_per_fold.csv")

SR, N_FFT, HOP, N_MELS, N_MFCC = 22050, 1024, 512, 128, 40
N_TIMING = 50          # 计时 clip 数
WARMUP = 5
DEVICE = torch.device("cpu")   # 延迟口径为 CPU batch1，与论文一致

# 既有 MFLOPs 测量（卷积 + 全连接算子计数，单条 5s clip）
MFLOPS = {"mel": 2070, "mfcc": 647}
FEAT_NICE = {"mel": "mel-CNN", "mfcc": "MFCC-CNN"}


def find_wav_dir():
    for d in WAV_DIR_CANDIDATES:
        if os.path.isdir(d):
            return d
    raise SystemExit("没找到 ESC-50 音频目录，请检查 CPS_BASE。")


WAV_DIR = find_wav_dir()


def featurize_mel(wav):
    mel = librosa.feature.melspectrogram(y=wav, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def featurize_mfcc(wav):
    return librosa.feature.mfcc(
        y=wav, sr=SR, n_fft=N_FFT, hop_length=HOP,
        n_mels=N_MELS, n_mfcc=N_MFCC, htk=False, norm="ortho", lifter=0
    ).astype(np.float32)


FEAT_FN = {"mel": featurize_mel, "mfcc": featurize_mfcc}


def load_wav(stem):
    wav, _ = librosa.load(os.path.join(WAV_DIR, stem + ".wav"), sr=SR, mono=True)
    return wav


def time_pipeline(stems, feat, model):
    """返回 (feat_extract_ms, cnn_infer_ms, e2e_ms)，CPU batch1，N_TIMING 条平均。"""
    fn = FEAT_FN[feat]
    # 预热
    for s in stems[:WARMUP]:
        x = fn(load_wav(s))
        xt = torch.tensor(x).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            model(xt)

    feat_ms, cnn_ms, e2e_ms = [], [], []
    for s in stems[:N_TIMING]:
        t0 = time.perf_counter()
        wav = load_wav(s)
        x = fn(wav)
        t1 = time.perf_counter()
        xt = torch.tensor(x).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            model(xt)
        t2 = time.perf_counter()
        feat_ms.append((t1 - t0) * 1000)
        cnn_ms.append((t2 - t1) * 1000)
        e2e_ms.append((t2 - t0) * 1000)
    return float(np.mean(feat_ms)), float(np.mean(cnn_ms)), float(np.mean(e2e_ms))


def train_cost():
    """从多种子折级 CSV 汇总训练时间 / 峰值显存（均值±SD，ddof=1）。"""
    if not os.path.isfile(PER_FOLD_CSV):
        return {}
    df = pd.read_csv(PER_FOLD_CSV)
    out = {}
    for feat in ("mel", "mfcc"):
        sub = df[df.feat == feat]
        if not len(sub):
            continue
        out[feat] = dict(
            train_min_mean=round(float(sub.train_min.mean()), 2),
            train_min_sd=round(float(sub.train_min.std(ddof=1)), 2),
            peak_mem_mb=round(float(sub.peak_mem_mb.mean()), 1),
            n_folds=len(sub),
        )
    return out


def main():
    meta = pd.read_csv(META)
    stems = meta["filename"].str.replace(".wav", "", regex=False).tolist()[:N_TIMING]

    model = SmallCNN(num_classes=50).to(DEVICE).eval()
    n_params = count_params(model)
    print(f"模型参数量: {n_params:,}")

    tr = train_cost()
    rows = []
    lines = ["R7 计算成本画像（CPU batch1；训练时间/显存来自 ESC-50 多种子折级记录）", ""]

    for feat in ("mel", "mfcc"):
        feat_ms, cnn_ms, e2e_ms = time_pipeline(stems, feat, model)
        row = dict(
            pipeline=FEAT_NICE[feat], feat=feat, params=n_params,
            mflops=MFLOPS[feat],
            feat_extract_ms=round(feat_ms, 2),
            cnn_infer_ms=round(cnn_ms, 2),
            e2e_ms=round(e2e_ms, 2),
        )
        if feat in tr:
            row.update(tr[feat])
        rows.append(row)
        lines.append(f"== {FEAT_NICE[feat]} ==")
        lines.append(f"  参数量 {n_params:,} ｜ MFLOPs {MFLOPS[feat]}")
        lines.append(f"  特征提取 {feat_ms:.2f} ms ｜ CNN 推理 {cnn_ms:.2f} ms ｜ 端到端 {e2e_ms:.2f} ms/clip")
        if feat in tr:
            t = tr[feat]
            lines.append(f"  训练 {t['train_min_mean']:.2f} ± {t['train_min_sd']:.2f} min/折 ｜ "
                         f"峰值显存 {t['peak_mem_mb']:.1f} MB（n={t['n_folds']}）")
        lines.append("")

    csv_path = os.path.join(str(OUT), "cost_profile.csv")
    fields = ["pipeline", "feat", "params", "mflops", "feat_extract_ms", "cnn_infer_ms",
              "e2e_ms", "train_min_mean", "train_min_sd", "peak_mem_mb", "n_folds"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    lines.append("口径备注：延迟为 CPU、batch size 1、N=50 clip 平均；CNN 前向用随机初始化模型，")
    lines.append("延迟与权重取值无关；MFLOPs 为卷积/全连接算子计数（既有测量）；训练时间/显存为多种子折级均值。")

    txt_path = os.path.join(str(OUT), "cost_profile.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print("成本 CSV:", csv_path)
    print("成本文本:", txt_path)


if __name__ == "__main__":
    main()
