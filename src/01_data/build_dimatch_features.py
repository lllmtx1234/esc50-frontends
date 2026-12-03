# -*- coding: utf-8 -*-
"""
R2 维度匹配 · 离线特征缓存（mel-40 与 DCT-128）。

对照矩阵（同一 STFT、同一 SmallCNN、同一训练预算，只改最终变换/维度）：
  mel-128  现有  log-mel   128 维
  dct-128  新增  全维 DCT  128 维（与 MFCC 同一 DCT 家族，不截断到 40）
  mfcc-40  现有  DCT 截断   40 维
  mel-40   新增  log-mel    40 维（同 STFT，仅取 40 个 mel 带）
  pca-mel-40 新增 PCA 压缩  40 维（每折在训练子集拟合，动态生成，不在此缓存）

本脚本只缓存两个可离线确定变换的前端：
  features/mel40/    每条 (40, 216)
  features/dct128/   每条 (128, 216)

用法（仓库根目录，先设好 CPS_BASE）：
    python src/01_data/build_dimatch_features.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE  # noqa: E402
import os, glob
import numpy as np
import librosa

AUDIO_DIR = os.path.join(BASE, "ESC-50-master", "audio")
OUT_MEL40 = os.path.join(BASE, "features", "mel40")
OUT_DCT128 = os.path.join(BASE, "features", "dct128")
os.makedirs(OUT_MEL40, exist_ok=True)
os.makedirs(OUT_DCT128, exist_ok=True)

SR = 22050
N_FFT = 1024
HOP = 512
N_MELS = 128
N_MFCC_FULL = 128   # 全维 DCT，不截断


def main():
    wavs = sorted(glob.glob(os.path.join(AUDIO_DIR, "*.wav")))
    print(f"共找到 {len(wavs)} 条音频")
    if len(wavs) == 0:
        raise FileNotFoundError("没找到 wav 文件，请检查 AUDIO_DIR 路径或设置 CPS_BASE")

    for i, path in enumerate(wavs):
        stem = os.path.splitext(os.path.basename(path))[0]
        y, _ = librosa.load(path, sr=SR, mono=True)

        # mel-40：同 STFT，仅把 mel 带数从 128 降到 40
        S40 = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT,
                                             hop_length=HOP, n_mels=40)
        mel40 = librosa.power_to_db(S40, ref=np.max).astype(np.float32)
        np.save(os.path.join(OUT_MEL40, stem + ".npy"), mel40)

        # dct-128：与现有 mfcc-40 同一 librosa MFCC/DCT 家族，只保留全部 128 系数
        dct128 = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC_FULL,
                                      n_fft=N_FFT, hop_length=HOP).astype(np.float32)
        np.save(os.path.join(OUT_DCT128, stem + ".npy"), dct128)

        if (i + 1) % 200 == 0:
            print(f"进度 {i+1}/{len(wavs)}")

    f0 = os.path.join(OUT_MEL40, os.listdir(OUT_MEL40)[0])
    print("mel40  样例 shape:", np.load(f0).shape, "(应为 (40, 216))")
    f1 = os.path.join(OUT_DCT128, os.listdir(OUT_DCT128)[0])
    print("dct128 样例 shape:", np.load(f1).shape, "(应为 (128, 216))")
    print("离线特征缓存完成。")


if __name__ == "__main__":
    main()
