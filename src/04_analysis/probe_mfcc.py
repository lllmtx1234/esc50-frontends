# -*- coding: utf-8 -*-
"""
Probe why MFCC folds behave differently (feature statistics per fold).
Probe: identify the MFCC parameters used when the feature cache was created
原理：用常见 librosa 参数组合重新提取前 5 个 clip 的 MFCC，
      与 .npy 的 mean/std 对比，挑出最匹配的组合。
运行：python probe_mfcc.py （2 分钟内跑完），结果自动保存 probe_output.txt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import os, numpy as np, pandas as pd, librosa
WAV_DIR = os.path.join(BASE, "ESC-50-master", "audio")
META = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")
SR = 22050
N_FFT, HOP, N_MFCC = 1024, 512, 40

meta = pd.read_csv(META)
stems = [r["filename"].replace(".wav", "") for _, r in meta.head(5).iterrows()]
targets = {}
for s in stems:
    targets[s] = np.load(os.path.join(BASE, "features", "mfcc", s + ".npy"))

def compare(a, b):
    """相对误差：mean 和 std 各占一半权重"""
    e_mean = abs(float(a.mean()) - float(b.mean())) / (abs(float(b.mean())) + 1e-6)
    e_std = abs(float(a.std()) - float(b.std())) / (abs(float(b.std())) + 1e-6)
    return e_mean + e_std

results = []
for n_mels in [128, 40]:
    for htk in [False, True]:
        for lifter in [0, 22, 40]:
            for norm in ["slaney", "ortho"]:
                errs = []
                for s in stems:
                    wav, _ = librosa.load(os.path.join(WAV_DIR, s + ".wav"), sr=SR, mono=True)
                    try:
                        m = librosa.feature.mfcc(
                            y=wav, sr=SR, n_fft=N_FFT, hop_length=HOP,
                            n_mels=n_mels, n_mfcc=N_MFCC, htk=htk,
                            norm=norm, lifter=lifter)
                    except Exception as e:
                        errs.append(999.0)
                        continue
                    if m.shape != targets[s].shape:
                        errs.append(999.0)
                        continue
                    errs.append(compare(targets[s], m))
                results.append((sum(errs) / len(errs), n_mels, htk, lifter, norm))

results.sort()
lines = []
lines.append("最匹配的参数组合（误差越小越匹配）：")
lines.append("  误差     n_mels   htk    lifter   mel_norm")
for err, nm, htk, lft, norm in results[:6]:
    lines.append(f"  {err:7.3f}   {nm:>6}   {str(htk):>5}   {lft:>6}   {norm}")
lines.append("")
lines.append("细节（最优组合在每个文件上的 mean/std）：")
best = results[0]
for s in stems:
    wav, _ = librosa.load(os.path.join(WAV_DIR, s + ".wav"), sr=SR, mono=True)
    m = librosa.feature.mfcc(y=wav, sr=SR, n_fft=N_FFT, hop_length=HOP,
                             n_mels=best[1], n_mfcc=N_MFCC, htk=best[2],
                             norm=best[4], lifter=best[3])
    lines.append(f"  {s[:26]:<28} npy mean={targets[s].mean():9.2f} std={targets[s].std():9.2f} | "
                 f"re mean={m.mean():9.2f} std={m.std():9.2f}")
lines.append("")
lines.append("判定：若最优组合误差接近 0（且每文件 npy 与 re 的 mean/std 近似相等），该组合就是缓存特征时用的参数。")
lines.append("若最优误差仍很大（> 0.5），说明缓存管线还有别的处理（如逐 clip 除以能量、自定义 DCT），")
lines.append("请对照 src/01_data/build_mel_mfcc.py 中提取 MFCC 的部分。")
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_output.txt")
with open(out, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
for ln in lines:
    print(ln)
print("已保存到:", out)
