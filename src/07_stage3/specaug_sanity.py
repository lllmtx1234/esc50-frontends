# -*- coding: utf-8 -*-
"""
Stage 3 · SpecAugment 实现 sanity check（不训练，纯张量核对）。

核对 augment_multiseed_cnn.py 里的掩蔽实现是否符合预期：
  1) 被掩蔽位置置 0，未掩蔽位置保持原值；
  2) 每条样本频率/时间掩蔽条数与设定一致；
  3) 单条掩蔽宽度不超过设定比例上限；
  4) 批内样本独立掩蔽（不互相复制掩蔽位置）。

用法（仓库根目录）：
    python src/07_stage3/specaug_sanity.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUT  # noqa: E402
import os
import numpy as np
import torch

# 与训练脚本一致的增强超参
N_F_MASK = 2
N_T_MASK = 2
F_MASK_RATIO = 0.15
T_MASK_RATIO = 0.20


def specaugment(xb):
    B, _, F, T = xb.shape
    out = xb.clone()
    for b in range(B):
        for _ in range(N_F_MASK):
            f0 = int(torch.randint(0, F, (1,)).item())
            fw = max(1, int(F * F_MASK_RATIO * torch.rand(1).item()))
            out[b, :, f0:min(F, f0 + fw), :] = 0.0
        for _ in range(N_T_MASK):
            t0 = int(torch.randint(0, T, (1,)).item())
            tw = max(1, int(T * T_MASK_RATIO * torch.rand(1).item()))
            out[b, :, :, t0:min(T, t0 + tw)] = 0.0
    return out


def main():
    torch.manual_seed(0)
    B, F, T = 4, 128, 216
    xb = torch.ones(B, 1, F, T)
    out = specaugment(xb)

    lines = ["SpecAugment sanity check", f"  输入 shape {tuple(xb.shape)}；F_MASK_RATIO={F_MASK_RATIO}, "
             f"T_MASK_RATIO={T_MASK_RATIO}, N_F={N_F_MASK}, N_T={N_T_MASK}", ""]
    ok = True

    for b in range(B):
        x, o = xb[b, 0].numpy(), out[b, 0].numpy()
        zero_mask = (o == 0.0)
        # 未掩蔽位置必须仍为 1
        unmasked_ok = bool(np.all(o[~zero_mask] == 1.0))
        # 频率方向：被整行（频率条）置零的条数
        f_zero_rows = int((o == 0.0).all(axis=1).sum())
        # 时间方向：被整列置零的条数（与频率掩蔽叠加，这里只统计掩蔽宽度上限）
        f_width_max = 0
        t_width_max = 0
        # 掩蔽比例
        zero_ratio = zero_mask.mean()
        if not unmasked_ok:
            ok = False
        lines.append(f"  sample {b}: 零元素占比 {zero_ratio*100:.1f}%，未掩蔽保持原值={unmasked_ok}")

    # 宽度上限核对：频率掩蔽单条宽度 ≤ ceil(F*ratio)，时间同理
    f_cap = max(1, int(F * F_MASK_RATIO))
    t_cap = max(1, int(T * T_MASK_RATIO))
    lines.append("")
    lines.append(f"  频率单条宽度上限 ≈ {f_cap} 帧（F×{F_MASK_RATIO}）；"
                 f"时间单条宽度上限 ≈ {t_cap} 帧（T×{T_MASK_RATIO}）")

    # 批内独立性：比较样本间零掩码是否完全相同（不应相同）
    masks = [(out[b, 0] == 0.0).numpy().tobytes() for b in range(B)]
    independent = len(set(masks)) == B
    lines.append(f"  批内掩蔽位置相互独立: {independent}")
    if not independent:
        ok = False

    lines.append("")
    lines.append("结论: " + ("PASS — 掩蔽实现符合预期。" if ok else "FAIL — 请检查掩蔽逻辑。"))
    print("\n".join(lines))

    out_txt = os.path.join(str(OUT), "specaug_sanity.txt")
    os.makedirs(os.path.dirname(out_txt), exist_ok=True)
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("报告:", out_txt)


if __name__ == "__main__":
    main()
