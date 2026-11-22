# -*- coding: utf-8 -*-
"""
Fold-level diagnostics: is the low accuracy under- or over-fitting?
诊断：.npy 特征是否做过 per-clip 标准化？（决定偏移实验结果是否可信）
运行：终端执行  python diagnose_folds.py （任意目录，2 分钟内跑完）
输出：对前 5 个 mel 和 5 个 MFCC 文件，打印 .npy 的 mean/std，
      以及用同一 wav 重新提取的 log-mel / MFCC 的 mean/std，自动保存 diagnose_output.txt。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import os, numpy as np, pandas as pd, librosa
WAV_DIR = os.path.join(BASE, "ESC-50-master", "audio")
META = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")
SR = 22050
N_FFT, HOP, N_MELS, N_MFCC = 1024, 512, 128, 40

def featurize(wav):
    mel = librosa.feature.melspectrogram(y=wav, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    logmel = librosa.power_to_db(mel, ref=np.max)
    mfcc = librosa.feature.mfcc(S=mel, sr=SR, n_mfcc=N_MFCC)
    return logmel.astype(np.float32), mfcc.astype(np.float32)

meta = pd.read_csv(META)
lines = []
lines.append("文件                          npy_mean   npy_std   re_mean   re_std")
for feat in ["mel", "mfcc"]:
    lines.append("=" * 62)
    lines.append("特征: " + feat)
    for _, row in meta.head(5).iterrows():
        stem = row["filename"].replace(".wav", "")
        a = np.load(os.path.join(BASE, "features", feat, stem + ".npy"))
        wav, _ = librosa.load(os.path.join(WAV_DIR, stem + ".wav"), sr=SR, mono=True)
        logmel, mfcc = featurize(wav)
        b = logmel if feat == "mel" else mfcc
        lines.append(f"{stem[:26]:<30} {a.mean():10.2f} {a.std():10.2f} {b.mean():10.2f} {b.std():10.2f}")
    lines.append("")

lines.append("判断标准：")
lines.append("  若 npy 的 mean 都接近 0 且 std 接近 1（明显小于重提值） -> .npy 做过 per-clip 标准化，")
lines.append("     偏移特征没做同样处理 -> 结果不可信，需要修复脚本重跑。")
lines.append("  若 npy 与重提特征的 mean/std 同数量级（如都几十到几百） -> 域一致，偏移结果是真实的。")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diagnose_output.txt")
with open(out, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
for ln in lines:
    print(ln)
print("已保存到:", out)
