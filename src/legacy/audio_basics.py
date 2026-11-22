"""
Legacy: first-day audio exploration. Kept for provenance, not part of the main pipeline.
Step: 音频基础 + librosa 入门
目标：搞懂采样率、单声道/双声道、波形，学会加载、重采样、转单声道
本脚本分两部分：
  前半段：用 numpy 自己造一段假音频，帮你理解概念
  后半段：真的加载一条 ESC-50 音频
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import os
import numpy as np
import librosa
import librosa.display  # 画图子模块，显式导入更保险
import matplotlib
matplotlib.use("Agg")  # 无显示环境也能保存图片（不会弹窗）
import matplotlib.pyplot as plt

# —— 解决中文显示问题：优先用微软雅黑，找不到就用系统里已有的中文字体 ——
def _pick_chinese_font():
    from matplotlib import font_manager
    candidates = ['Microsoft YaHei', 'Microsoft YaHei UI', 'SimHei', 'SimSun', 'DengXian', 'WenQuanYi Micro Hei']
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    # 实在没有中文字体，就跳过中文（避免满屏警告）
    return None

_cn = _pick_chinese_font()
if _cn:
    plt.rcParams['font.sans-serif'] = [_cn]
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 0. 自己造一段"音频"来练手
#    一段 3 秒、44100Hz、双声道的声音（两个不同频率叠加）
# ============================================================
sr_orig = 44100          # 原始采样率
duration = 3.0           # 时长 3 秒
t = np.linspace(0, duration, int(sr_orig * duration), endpoint=False)

# 左声道：440Hz（A音），右声道：554Hz（C#音）
left  = np.sin(2 * np.pi * 440 * t)
right = np.sin(2 * np.pi * 554 * t)
fake_stereo = np.stack([left, right], axis=0)   # shape = (2, 132300)

print("=" * 55)
print("【1】采样率 / 声道 / 波形 到底是啥")
print("=" * 55)
print(f"假音频 shape = {fake_stereo.shape}")
print(f"  -> 第0维=2 表示双声道（左耳、右耳）")
print(f"  -> 第1维={fake_stereo.shape[1]} 表示总共的采样点")
print(f"采样率 = {sr_orig} Hz，即每秒钟记录 {sr_orig} 个数字")
print(f"时长 = 采样点 / 采样率 = {fake_stereo.shape[1]/sr_orig:.1f} 秒")
print()
print("一句话：音频就是一串数字。数字越多（采样率高）= 声音越细腻。")
print("        双声道就是两组数字，单声道就是一组数字。")
print("        把这些数字画出来，就是'波形图'。")

# ============================================================
# 1. 双声道 -> 单声道
# ============================================================
print()
print("=" * 55)
print("【2】转单声道：两个声道取平均")
print("=" * 55)
fake_mono = np.mean(fake_stereo, axis=0)
print(f"双声道 shape = {fake_stereo.shape}")
print(f"单声道 shape = {fake_mono.shape}  （通道维没了，只剩一条曲线）")

# ============================================================
# 2. 重采样：44100Hz -> 22050Hz
# ============================================================
print()
print("=" * 55)
print("【3】重采样：把采样率从 44100 改成 22050")
print("=" * 55)
y_22050 = librosa.resample(fake_mono, orig_sr=44100, target_sr=22050)
print(f"重采样前：采样率=44100Hz, 采样点={len(fake_mono)}")
print(f"重采样后：采样率=22050Hz, 采样点={len(y_22050)}")
print(f"时长不变：{len(fake_mono)/44100:.2f}秒 -> {len(y_22050)/22050:.2f}秒")
print()
print("一句话：重采样就是把数字'抽稀/插值'。")
print("        采样率降一半，采样点也降一半，但声音长度不变。")

# ============================================================
# 3. 波形图
# ============================================================
print()
print("=" * 55)
print("【4】画波形图")
print("=" * 55)
plt.figure(figsize=(10, 4))
librosa.display.waveshow(y_22050, sr=22050)
plt.title("波形图：横轴=时间，纵轴=振幅")
plt.xlabel("时间（秒）")
plt.ylabel("振幅")
plt.tight_layout()

script_dir = os.path.join(REPO, 'figures')
save_path = os.path.join(script_dir, "waveform_preview.png")
plt.savefig(save_path, dpi=100)
print(f"波形图已保存 -> {save_path}")

# ============================================================
# 4. 【新增】真实练手：加载一条 ESC-50 音频，打印采样率和时长
#    这是本步骤的核心检查
# ============================================================
print()
print("=" * 55)
print("【5】真刀真枪：加载 ESC-50 里的真实音频")
print("=" * 55)
real_path = os.path.join(BASE, "ESC-50-master", "audio", "1-100032-A-0.wav")

# 按原始格式读一遍：sr=None = 不转换，它本来是多少就是多少
y_raw, sr_raw = librosa.load(real_path, sr=None, mono=True)
print(f"原始文件：{len(y_raw)} 个采样点，采样率 {sr_raw} Hz，时长 {len(y_raw)/sr_raw:.2f} 秒")

# CNN 专用：读的时候顺手转成 22050Hz 单声道
y_cnn, sr_cnn = librosa.load(real_path, sr=22050, mono=True)
print(f"CNN 版：{len(y_cnn)} 个采样点 @ {sr_cnn} Hz（时长 {len(y_cnn)/sr_cnn:.2f} 秒）")

# YAMNet 专用：读的时候顺手转成 16000Hz 单声道
y_yam, sr_yam = librosa.load(real_path, sr=16000, mono=True)
print(f"YAMNet 版：{len(y_yam)} 个采样点 @ {sr_yam} Hz（时长 {len(y_yam)/sr_yam:.2f} 秒）")

print()
print("预期数字：ESC-50 每条是 5.00 秒")
print("  原始版应为 220500 点 @ 44100Hz；CNN 版 110250 点；YAMNet 版 80000 点")

# ============================================================
# 5. 今日小结
# ============================================================
print("=" * 55)
print("【今日小结】务必记住")
print("=" * 55)
print("  1. 音频 = 一串数字（一维数组），采样率决定每秒几个数字")
print("  2. CNN 用 22050Hz，YAMNet 必须用 16000Hz，别搞混")
print("  3. 双声道 -> 单声道：np.mean(立体声, axis=0)")
print("  4. 重采样：librosa.resample(y, orig_sr=?, target_sr=?)")
print("  5. 一行搞定加载：y, sr = librosa.load(path, sr=22050, mono=True)")
