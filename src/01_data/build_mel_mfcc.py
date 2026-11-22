# -*- coding: utf-8 -*-
"""
Cache log-mel (1x128x216) and MFCC (1x40x216) features for every clip.
批量特征提取
大白话：把2000条音频一次性全部变成特征图片，存成小文件。
以后训练模型直接读文件，不用每次重新算，省时。
跑完会在 data/features/ 下得到两个文件夹：
  mel/   每条音频一个 .npy，shape=(128, 216)
  mfcc/  每条音频一个 .npy，shape=(40, 216)
用法：先激活环境  conda activate base   再  python build_mel_mfcc.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import os, glob
import numpy as np
import librosa

# ===== 路径（和你之前的文件夹保持一致）=====
AUDIO_DIR = os.path.join(BASE, "ESC-50-master", "audio")
OUT_MEL   = os.path.join(BASE, "features", "mel")
OUT_MFCC  = os.path.join(BASE, "features", "mfcc")
os.makedirs(OUT_MEL, exist_ok=True)
os.makedirs(OUT_MFCC, exist_ok=True)

# ===== 固定参数（和提案完全一致，别改）=====
SR    = 22050
N_FFT = 1024
HOP   = 512
N_MELS = 128
N_MFCC = 40

def main():
    wavs = sorted(glob.glob(os.path.join(AUDIO_DIR, "*.wav")))
    print(f"共找到 {len(wavs)} 条音频")
    if len(wavs) == 0:
        raise FileNotFoundError("没找到wav文件，请检查 AUDIO_DIR 路径")

    for i, path in enumerate(wavs):
        stem = os.path.splitext(os.path.basename(path))[0]  # 如 1-100032-A-0
        y, _ = librosa.load(path, sr=SR, mono=True)

        # log-mel 谱
        S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT,
                                           hop_length=HOP, n_mels=N_MELS)
        log_mel = librosa.power_to_db(S, ref=np.max).astype(np.float32)
        np.save(os.path.join(OUT_MEL, stem + ".npy"), log_mel)

        # MFCC
        mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC,
                                    n_fft=N_FFT, hop_length=HOP).astype(np.float32)
        np.save(os.path.join(OUT_MFCC, stem + ".npy"), mfcc)

        if (i + 1) % 200 == 0:
            print(f"进度 {i+1}/{len(wavs)}")

    # 自检：随便读一个文件确认形状对
    f0 = os.path.join(OUT_MEL, os.listdir(OUT_MEL)[0])
    print("mel  样例 shape:", np.load(f0).shape, "(应该是 (128, 216))")
    f1 = os.path.join(OUT_MFCC, os.listdir(OUT_MFCC)[0])
    print("mfcc 样例 shape:", np.load(f1).shape, "(应该是 (40, 216))")
    print("全部完成！")

if __name__ == "__main__":
    main()
