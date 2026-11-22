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

    print("完成。同一个模型两种特征都能用，参数量一样（公平对比）。")
