# -*- coding: utf-8 -*-
"""
Stage 3 · 中间维度 log-mel 特征缓存（64 / 80 / 96 带）。

与现有 mel-128 / mel-40 同一 STFT、同一 power_to_db(ref=np.max) 口径，
只改 n_mels，用于补全 128 -> 96 -> 80 -> 64 -> 40 的维度-性能曲线。

输出（每条 (n_mels, 216) float32）：
  features/mel64/  features/mel80/  features/mel96/

用法（仓库根目录，先设好 CPS_BASE）：
    python src/07_stage3/build_dimcurve_features.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE  # noqa: E402
import os, glob
import numpy as np
import librosa

AUDIO_DIR = os.path.join(BASE, "ESC-50-master", "audio")
SR = 22050
N_FFT = 1024
HOP = 512
DIMENSIONS = [64, 80, 96]

OUT_DIRS = {d: os.path.join(BASE, "features", f"mel{d}") for d in DIMENSIONS}
for d in OUT_DIRS.values():
    os.makedirs(d, exist_ok=True)


def main():
    wavs = sorted(glob.glob(os.path.join(AUDIO_DIR, "*.wav")))
    print(f"共找到 {len(wavs)} 条音频")
    if len(wavs) == 0:
        raise FileNotFoundError("没找到 wav 文件，请检查 AUDIO_DIR 路径或设置 CPS_BASE")

    for i, path in enumerate(wavs):
        stem = os.path.splitext(os.path.basename(path))[0]
        y, _ = librosa.load(path, sr=SR, mono=True)
        for d in DIMENSIONS:
            S = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=N_FFT,
                                               hop_length=HOP, n_mels=d)
            mel = librosa.power_to_db(S, ref=np.max).astype(np.float32)
            np.save(os.path.join(OUT_DIRS[d], stem + ".npy"), mel)
        if (i + 1) % 200 == 0:
            print(f"进度 {i+1}/{len(wavs)}")

    for d in DIMENSIONS:
        f0 = os.path.join(OUT_DIRS[d], os.listdir(OUT_DIRS[d])[0])
        print(f"mel{d} 样例 shape:", np.load(f0).shape, f"(应为 ({d}, 216))")
    print("中间维度特征缓存完成。")


if __name__ == "__main__":
    main()
