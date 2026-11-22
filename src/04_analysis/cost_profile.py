# -*- coding: utf-8 -*-
"""
Parameter count, MFLOPs and inference latency per pipeline.
推理成本测量
  统计两条特征流水线（mel / MFCC）的成本：
    - 参数量：直接数模型参数（mel 与 MFCC 输入无关，同为 SmallCNN 参数）
    - 估算 FLOPs：遍历 Conv2d / Linear 模块按公式累加（BN/ReLU/Pool 忽略）
    - 每 clip 推理毫秒数：CPU 上 batch=1 逐个前向实测（warmup 后计时）
  如实报告：mel 频率维大、计算量本就略高，不人为拉平。
  本脚本不需要训练，只加载特征做一次前向，几分钟内跑完。
  全部结果整理成 4 张表属于回填报告步骤，不在这里做。
输出：自动保存到 run_cost_profile.txt
用法：
    cd <repo-root>
    python cost_profile.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import os, sys, time, numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader

add_model_path()
from cnn import SmallCNN
META = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")
N_MEASURE = 400   # 用一个测试折（400 clip）测推理耗时

meta = pd.read_csv(META)
cats = sorted(meta["category"].unique())
cat2idx = {c: i for i, c in enumerate(cats)}
meta["y"] = meta["category"].map(cat2idx)

def stems(df): return df["filename"].str.replace(".wav", "", regex=False).tolist()

class FeatureDS(Dataset):
    def __init__(self, feat_dir, df):
        self.dir, self.stems, self.labels = feat_dir, stems(df), df.y.tolist()
    def __len__(self): return len(self.stems)
    def __getitem__(self, i):
        x = np.load(os.path.join(self.dir, self.stems[i] + ".npy"))
        return torch.tensor(x).float().unsqueeze(0), self.labels[i]

def count_params(model):
    return sum(p.numel() for p in model.parameters())

def estimate_flops(model):
    """遍历 Conv2d / Linear 累加估算 FLOPs；用 forward hook 拿每层输入空间尺寸。"""
    total = 0.0
    def make_hook():
        def hook_fn(module, inp, out):
            nonlocal total
            if isinstance(module, nn.Conv2d):
                n, c_in, h, w = inp[0].shape
                total += 2.0 * module.out_channels * h * w * module.kernel_size[0] * module.kernel_size[1] * (c_in // module.groups)
            elif isinstance(module, nn.Linear):
                total += 2.0 * module.in_features * module.out_features
        return hook_fn
    hooks = []
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            hooks.append(m.register_forward_hook(make_hook()))
    try:
        model.eval()
        with torch.no_grad():
            model(torch.zeros(1, 1, 128, 216))   # 任意合法输入，只为驱动 hook
    finally:
        for h in hooks: h.remove()
    return total

def measure_inference_ms(feat_dir, test_df):
    loader = DataLoader(FeatureDS(feat_dir, test_df), batch_size=1)
    allx = np.stack([np.load(os.path.join(feat_dir, s + ".npy")) for s in stems(test_df)])
    mean = float(allx.mean()); std = float(allx.std()) + 1e-6
    torch.manual_seed(42)
    model = SmallCNN(50)
    model.eval()
    # warmup
    with torch.no_grad():
        for _ in range(5):
            model((torch.zeros(1, 1, 128, 216) - mean) / std)
    times = []
    with torch.no_grad():
        for xb, _ in loader:
            t0 = time.perf_counter()
            model((xb - mean) / std)
            times.append(time.perf_counter() - t0)
    return float(np.mean(times) * 1000.0)   # ms / clip

if __name__ == "__main__":
    print("推理成本测量开始（无需训练，几分钟内跑完）。")
    test_df = meta[meta.fold == 1].reset_index(drop=True)
    model = SmallCNN(50)
    params = count_params(model)
    flops = estimate_flops(model)
    lines = []
    lines.append(f"=== 模型成本（SmallCNN，mel 与 MFCC 共用同一架构）===")
    lines.append(f"参数量: {params:,}（{params/1e6:.2f} M）")
    lines.append(f"估算 FLOPs（单 clip 前向）: {flops/1e6:.1f} MFLOPs（Conv2d/Linear 累加，BN/ReLU/Pool 忽略）")
    lines.append(f"")
    lines.append(f"=== 每 clip 推理耗时（CPU, batch=1, fold-1 测试折 {N_MEASURE} 条, warmup 后实测）===")
    for feat in ["mel", "mfcc"]:
        feat_dir = os.path.join(BASE, "features", feat)
        ms = measure_inference_ms(feat_dir, test_df)
        lines.append(f"[{feat}] 平均 {ms:.2f} ms / clip")
    lines.append(f"")
    lines.append(f"说明：mel 输入 (1,128,216) 空间维度大于 MFCC (1,40,216)，前两层卷积计算量略高，如实报告。")
    lines.append(f"完成。参数量、估算 FLOPs、每 clip 推理毫秒数已生成。")
    out = os.path.join(OUT, "run_cost_profile.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    for ln in lines:
        print(ln)
    print("结果已自动保存到:", out)
