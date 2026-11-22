"""
Sanity-check one audio clip: waveform, log-mel and MFCC, plus the front-end parameters.
Step: 提取 log-梅尔频谱 + MFCC
参数按提案定死（不能改，否则对比不公平）：
  采样率 22050Hz（CNN 用）、n_fft=1024、hop_length=512
  梅尔带数=128、MFCC 系数数=40
预期输出维度：梅尔 (128, 216)、MFCC (40, 216)
输出两张特征图到 figures/：mel_preview.png 和 mfcc_preview.png
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import os
import numpy as np
import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")  # 不弹窗，直接存图
import matplotlib.pyplot as plt

# —— 中文字体兜底——
def _pick_chinese_font():
    from matplotlib import font_manager
    for name in ['Microsoft YaHei', 'SimHei', 'SimSun', 'DengXian']:
        if name in {f.name for f in font_manager.fontManager.ttflist}:
            return name
    return None

_cn = _pick_chinese_font()
if _cn:
    plt.rcParams['font.sans-serif'] = [_cn]
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 提案定死的参数 —— 不许改！
# ============================================================
SR      = 22050   # CNN 专用采样率
N_FFT   = 1024    # 每次分析 1024 个采样点（约 46ms）
HOP     = 512     # 每 512 点跳一次（相邻两帧重叠一半）
N_MELS  = 128     # 梅尔频谱：128 个频率通道
N_MFCC  = 40      # MFCC：40 个系数

# ============================================================
# 1. 加载一条真实音频（22050Hz、单声道，与上游步骤一致）
# ============================================================
audio_path = os.path.join(BASE, "ESC-50-master", "audio", "1-100032-A-0.wav")
y, sr = librosa.load(audio_path, sr=SR, mono=True)
print("=" * 55)
print("【1】读入音频")
print("=" * 55)
print(f"音频：{len(y)} 个采样点 @ {sr}Hz，时长 {len(y)/sr:.1f} 秒")

# ============================================================
# 2. 提取 log-梅尔频谱
# ============================================================
# melspectrogram：把声音切成一帧帧，每帧算出 128 个"人耳感知频率"的能量
S = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
# power_to_db：转成分贝（对数刻度），更接近人耳听感，颜色对比更强
log_S = librosa.power_to_db(S, ref=np.max)
print()
print("=" * 55)
print("【2】log-梅尔频谱")
print("=" * 55)
print(f"shape = {log_S.shape}    <- 第1维 128=频率通道，第2维 216=时间帧")
print(f"正确答案应为 (128, 216)，对得上 = 参数全对")

# ============================================================
# 3. 提取 MFCC（和上面用完全相同的分帧参数）
# ============================================================
mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP)
print()
print("=" * 55)
print("【3】MFCC")
print("=" * 55)
print(f"shape = {mfcc.shape}    <- 第1维 40=系数个数，第2维 216=时间帧")
print(f"正确答案应为 (40, 216)")

# ============================================================
# 4. 单片段标准化：减均值、除以标准差
#    作用：消除不同录音"音量大小"的影响，让模型只听声音内容
# ============================================================
def standardize(x):
    return (x - x.mean()) / (x.std() + 1e-8)   # +1e-8 防止除以0

log_S_n = standardize(log_S)
mfcc_n  = standardize(mfcc)
print()
print("=" * 55)
print("【4】标准化后")
print("=" * 55)
print(f"梅尔：均值={log_S_n.mean():.4f}（应≈0），标准差={log_S_n.std():.4f}（应≈1）")
print(f"MFCC：均值={mfcc_n.mean():.4f}（应≈0），标准差={mfcc_n.std():.4f}（应≈1）")

# ============================================================
# 5. 画两张特征图存盘
# ============================================================
script_dir = os.path.join(REPO, 'figures')

fig, ax = plt.subplots(figsize=(9, 4))
librosa.display.specshow(log_S_n, sr=sr, hop_length=HOP,
                         x_axis="time", y_axis="mel", ax=ax)
ax.set_title("log-梅尔频谱 shape=(128, 216)：横=时间，纵=人耳频率，亮=能量强")
fig.tight_layout()
fig.savefig(os.path.join(script_dir, "mel_preview.png"), dpi=110)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4))
librosa.display.specshow(mfcc_n, sr=sr, hop_length=HOP,
                         x_axis="time", ax=ax)
ax.set_title("MFCC shape=(40, 216)：横=时间，纵=40个系数")
fig.tight_layout()
fig.savefig(os.path.join(script_dir, "mfcc_preview.png"), dpi=110)
plt.close(fig)

print()
print("=" * 55)
print("【5】图片已保存")
print("=" * 55)
print(f"  {os.path.join(script_dir, 'mel_preview.png')}")
print(f"  {os.path.join(script_dir, 'mfcc_preview.png')}")

# ============================================================
# 6. 今日必记（要写进报告）
# ============================================================
print("=" * 55)
print("【今日小结】")
print("=" * 55)
print("  梅尔频谱：128 维频率 × 216 帧 → 输入 CNN 的是 [128, 216] 的'图'")
print("  MFCC：    40 维系数 × 216 帧 → 输入 CNN 的是 [40, 216] 的'图'")
print("  同一模型、同样参数，只换输入特征 = 你的受控对比实验")
