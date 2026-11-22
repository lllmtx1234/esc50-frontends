# -*- coding: utf-8 -*-
"""
Cache frozen YAMNet embeddings (1024-d) using the pure-PyTorch port.
纯 PyTorch 版 YAMNet 流水线（不依赖 TensorFlow）
大白话：同样是让"音频专家"读每条音频吐出1024维摘要，
但这次模型直接跑在你已有的 PyTorch 环境里，不用 TensorFlow。

【先装包】（Anaconda Prompt 里）：
    pip install torch-vggish-yamnet

【再运行】：
    python build_yamnet.py

注意：音频仍然必须是 16kHz 单声道（YAMNet 的硬要求）。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, add_model_path  # noqa: E402
import os, glob
import numpy as np
import librosa
import torch
AUDIO_DIR = os.path.join(BASE, "ESC-50-master", "audio")
YAMNET_DIR = os.path.join(BASE, "features", "yamnet")
os.makedirs(YAMNET_DIR, exist_ok=True)

def main():
    from torch_vggish_yamnet import yamnet
    from torch_vggish_yamnet.input_proc import WaveformToInput

    print("加载 PyTorch 版 YAMNet（首次会自动下载预训练权重）...")
    model = yamnet.yamnet(pretrained=True)
    model.eval()
    converter = WaveformToInput()

    wavs = sorted(glob.glob(os.path.join(AUDIO_DIR, "*.wav")))
    print(f"共 {len(wavs)} 条音频")

    with torch.no_grad():
        for i, path in enumerate(wavs):
            stem = os.path.splitext(os.path.basename(path))[0]
            # 关键：重采样到 16kHz、单声道
            y, sr = librosa.load(path, sr=16000, mono=True)
            assert sr == 16000

            # 波形必须是 二维 (1, 时间步)：第0维=通道数
            x = torch.tensor(y, dtype=torch.float32).unsqueeze(0)
            in_tensor = converter(x, 16000)

            # embeddings: (帧数, 1024)
            emb, _ = model(in_tensor)
            clip_emb = emb.mean(dim=0).cpu().numpy().astype(np.float32)  # (1024,)

            np.save(os.path.join(YAMNET_DIR, stem + ".npy"), clip_emb)

            if (i + 1) % 200 == 0:
                print(f"进度 {i+1}/{len(wavs)}")

    f0 = os.path.join(YAMNET_DIR, os.listdir(YAMNET_DIR)[0])
    print("yamnet 样例 shape:", np.load(f0).shape, "(应该是 (1024,))")
    print("全部完成！")

if __name__ == "__main__":
    main()
