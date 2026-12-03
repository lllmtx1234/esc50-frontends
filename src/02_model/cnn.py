# -*- coding: utf-8 -*-
"""
SmallCNN: three conv blocks (64/128/256) + BN + ReLU + MaxPool, GAP, Linear 256->50; 383,410 parameters.
Step: 搭轻量级 CNN
大白话：就是"分类器的大脑"——输入一张特征图，输出50个类别的分数。
结构：3个卷积块(卷积+批归一化+激活+池化) -> 全局平均池化 -> 全连接分类层

用法：
    python src/02_model/train_fold.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import torch
import torch.nn as nn

class SmallCNN(nn.Module):
    def __init__(self, num_classes=50):
        super().__init__()
        self.features = nn.Sequential(
            # 块1: 输入1通道(mel图是单通道)
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                      # 128x216 -> 64x108

            # 块2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                      # -> 32x54

            # 块3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                      # -> 16x27
        )
        # 全局平均池化：不管输入图多大，都压成 256 个数
        self.gap = nn.AdaptiveAvgPool2d(1)
        # 分类层：256个数 -> 50个类别分数
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x).flatten(1)
        return self.classifier(x)             # (batch, 50)


class WideCNN(nn.Module):
    """Wider three-block CNN (128/256/512) for the capacity × dimensionality sweep.

    Same block layout, normalisation, pooling and GAP as SmallCNN; only the
    channel widths are enlarged so the capacity comparison stays controlled.
    About 1.50M parameters on 50 classes.
    """
    def __init__(self, num_classes=50):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x).flatten(1)
        return self.classifier(x)


class ProjCNN(nn.Module):
    """Learnable linear projection 128 -> 40 followed by the standard SmallCNN.

    The projection is a 1x1 convolution over the band (channel) dimension, i.e.
    a learnable 128x40 linear map applied to every time frame. It belongs to
    the same linear family as PCA, the DCT and the mel filterbank, and is
    trained jointly with the classifier under the same protocol.
    """
    def __init__(self, num_classes=50, in_bands=128, proj_bands=40):
        super().__init__()
        self.proj = nn.Conv2d(in_bands, proj_bands, kernel_size=1)
        self.cnn = SmallCNN(num_classes)

    def forward(self, x):
        h = x.squeeze(1)                       # (B, 128, frames)
        h = self.proj(h.unsqueeze(2))          # conv 需 4 维: (B, 128, 1, frames) -> (B, 40, 1, frames)
        h = h.squeeze(2).unsqueeze(1)          # (B, 1, 40, frames)，交回 SmallCNN
        return self.cnn(h)


def build_model(name, num_classes=50):
    """Factory used by the capacity sweep; keeps the protocol identical."""
    if name == "small":
        return SmallCNN(num_classes)
    if name == "wide":
        return WideCNN(num_classes)
    if name == "proj":
        return ProjCNN(num_classes)
    raise ValueError(f"unknown model: {name}")


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = SmallCNN(num_classes=50)

    n = count_params(model)
    print(f"模型参数量: {n:,}  ({n/10000:.1f} 万)")
    assert n < 1_000_000, "太大了，不符合轻量级要求"

    # 验证1: 喂一张mel形状的假图 (1,128,216)
    fake_mel = torch.randn(4, 1, 128, 216)     # batch=4
    out = model(fake_mel)
    print("输入 mel (4,1,128,216) -> 输出形状:", tuple(out.shape), "(应为 (4, 50))")

    # 验证2: 喂MFCC形状 (40,216) 也能跑通（同一个模型不改一行）
    fake_mfcc = torch.randn(4, 1, 40, 216)
    out2 = model(fake_mfcc)
    print("输入 mfcc (4,1,40,216) -> 输出形状:", tuple(out2.shape), "(应为 (4, 50))")

    # 加宽版：容量扫描对照模型，128/256/512 通道
    wide = WideCNN(num_classes=50)
    nw = count_params(wide)
    print(f"WideCNN 参数量: {nw:,}  ({nw/10000:.1f} 万)")
    out3 = wide(torch.randn(4, 1, 128, 216))
    out4 = wide(torch.randn(4, 1, 40, 216))
    print("WideCNN 输出形状:", tuple(out3.shape), tuple(out4.shape), "(应为 (4, 50) (4, 50))")

    # 可学习线性投影：128->40 线性层 + SmallCNN
    proj = ProjCNN(num_classes=50)
    nproj = count_params(proj)
    print(f"ProjCNN 参数量: {nproj:,}  ({nproj/10000:.1f} 万)")
    out5 = proj(torch.randn(4, 1, 128, 216))
    print("ProjCNN 输出形状:", tuple(out5.shape), "(应为 (4, 50))")

    print("完成。同一个模型两种特征都能用，参数量一样（公平对比）。")
