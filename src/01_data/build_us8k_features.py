# -*- coding: utf-8 -*-
"""
Stage 3 · Cache log-mel and MFCC features for UrbanSound8K.

对齐 ESC-50 的前端参数：22050 Hz、n_fft 1024、hop 512、128 mel、40 MFCC。
US8K 切片时长不一（<=4 s），统一把时间维 pad / 截断到 216 帧，使特征图尺寸
与 ESC-50 缓存一致，跨数据集对照时输入形状不是变量。短片段在时间维末尾补零，
长片段截取前 216 帧。

输出（features_us8k/ 下，与 ESC-50 的 features/ 分开存放）：
  mel/<stem>.npy   shape=(128, 216) float32
  mfcc/<stem>.npy  shape=(40, 216)  float32

用法（仓库根目录，本机已装好 librosa）：
    python src/01_data/build_us8k_features.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import (BASE, US8K_META, US8K_AUDIO, US8K_FEATS,
                    SAMPLE_RATE, N_FFT, HOP, N_MELS, N_MFCC,
                    US8K_TARGET_FRAMES, US8K_N_CLASS)  # noqa: E402
import os
import numpy as np
import pandas as pd
import librosa

OUT_MEL = os.path.join(str(US8K_FEATS), "mel")
OUT_MFCC = os.path.join(str(US8K_FEATS), "mfcc")
os.makedirs(OUT_MEL, exist_ok=True)
os.makedirs(OUT_MFCC, exist_ok=True)

TARGET_T = US8K_TARGET_FRAMES


def fix_length(feat):
    """时间维 pad 到 TARGET_T（末尾补零）或截断到前 TARGET_T 帧。"""
    F, T = feat.shape
    if T < TARGET_T:
        feat = np.pad(feat, ((0, 0), (0, TARGET_T - T)), mode="constant")
    elif T > TARGET_T:
        feat = feat[:, :TARGET_T]
    return feat.astype(np.float32)


def main():
    if not os.path.isfile(US8K_META):
        raise FileNotFoundError(
            "找不到 US8K 元数据：%s\n请先按 data/README.md 下载并解压 UrbanSound8K，"
            "或设置 CPS_BASE 指向数据目录。" % US8K_META)

    meta = pd.read_csv(US8K_META)
    print(f"元数据共 {len(meta)} 条；目标 {US8K_N_CLASS} 类、10 折")

    n_done = n_skip = 0
    missing = []
    for i, row in meta.iterrows():
        fname = str(row["slice_file_name"])
        stem = os.path.splitext(fname)[0]
        fold = int(row["fold"])
        wav = os.path.join(str(US8K_AUDIO), f"fold{fold}", fname)

        mel_out = os.path.join(OUT_MEL, stem + ".npy")
        mfcc_out = os.path.join(OUT_MFCC, stem + ".npy")
        if os.path.isfile(mel_out) and os.path.isfile(mfcc_out):
            n_skip += 1
            continue

        if not os.path.isfile(wav):
            missing.append(wav)
            continue

        y, _ = librosa.load(wav, sr=SAMPLE_RATE, mono=True)

        S = librosa.feature.melspectrogram(y=y, sr=SAMPLE_RATE, n_fft=N_FFT,
                                           hop_length=HOP, n_mels=N_MELS)
        log_mel = fix_length(librosa.power_to_db(S, ref=np.max))
        np.save(mel_out, log_mel)

        mfcc = fix_length(librosa.feature.mfcc(
            y=y, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP))
        np.save(mfcc_out, mfcc)

        n_done += 1
        if (n_done + n_skip) % 500 == 0:
            print(f"进度 {n_done + n_skip}/{len(meta)}")

    print(f"新提取 {n_done} 条，已存在跳过 {n_skip} 条，缺失音频 {len(missing)} 条")
    if missing:
        print("前 5 个缺失文件：")
        for m in missing[:5]:
            print("  ", m)

    if n_done + n_skip > 0:
        f0 = os.path.join(OUT_MEL, os.listdir(OUT_MEL)[0])
        f1 = os.path.join(OUT_MFCC, os.listdir(OUT_MFCC)[0])
        print("mel  样例 shape:", np.load(f0).shape, "(应为 (128, %d))" % TARGET_T)
        print("mfcc 样例 shape:", np.load(f1).shape, "(应为 (40, %d))" % TARGET_T)
    print("全部完成。")


if __name__ == "__main__":
    main()
