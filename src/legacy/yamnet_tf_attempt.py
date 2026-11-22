# -*- coding: utf-8 -*-
"""
Legacy: TensorFlow-Hub YAMNet attempt that failed to load on Windows. Documented as P1 in the report.
YAMNet 单独 16kHz 流水线
大白话：YAMNet 是个现成的"音频识别老手"，我们不用训练它，
只要把每条音频喂进去，它吐出来一段1024维的"理解摘要"，存下来以后用。

⚠️ 关键：YAMNet 只吃 16kHz 的音频！用错采样率结果会差非常多。

【第一次运行前先装库】（在 Anaconda Prompt 里）：
    pip install tensorflow tensorflow-hub
装好后运行：
    python src/legacy/yamnet_tf_attempt.py
跑完会在 data/features/yamnet/ 下得到每条音频一个 .npy，shape=(1024,)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, add_model_path  # noqa: E402
import os, glob
import numpy as np
import librosa
AUDIO_DIR = os.path.join(BASE, "ESC-50-master", "audio")
YAMNET_DIR = os.path.join(BASE, "features", "yamnet")
os.makedirs(YAMNET_DIR, exist_ok=True)

def main():
    import tensorflow_hub as hub  # 装好了才能 import
    print("加载 YAMNet（第一次会自动下载，请耐心等）...")
    model = hub.load("https://tfhub.dev/google/yamnet/1")

    wavs = sorted(glob.glob(os.path.join(AUDIO_DIR, "*.wav")))
    print(f"共 {len(wavs)} 条音频")

    for i, path in enumerate(wavs):
        stem = os.path.splitext(os.path.basename(path))[0]
        # 关键步骤：重采样到 16kHz、单声道
        y, sr = librosa.load(path, sr=16000, mono=True)
        assert sr == 16000, "采样率不对！"
        y = y.astype(np.float32)

        # 输出: scores(每帧521类), embeddings(每帧1024维), 谱图
        scores, embeddings, _ = model(y)
        clip_emb = embeddings.numpy().mean(axis=0)  # 把一整条音频的帧平均成一个向量
        np.save(os.path.join(YAMNET_DIR, stem + ".npy"), clip_emb.astype(np.float32))

        if (i + 1) % 200 == 0:
            print(f"进度 {i+1}/{len(wavs)}")

    f0 = os.path.join(YAMNET_DIR, os.listdir(YAMNET_DIR)[0])
    print("yamnet 样例 shape:", np.load(f0).shape, "(应该是 (1024,))")
    print("全部完成！")

if __name__ == "__main__":
    main()
