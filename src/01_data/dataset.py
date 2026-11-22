# -*- coding: utf-8 -*-
"""
Torch Dataset/DataLoader over the cached features, with the 80/20 split inside each fold.
Step: 写一个"数据自动发货员"（Dataset + DataLoader）
大白话：训练模型时不能手动一条条喂，这个类负责：
  - 按官方折挑出训练集（fold 1 留作测试，绝不碰）
  - 自动从硬盘读出每条特征 + 找到它的类别编号
  - 每次打包32条（一个batch）发给模型

用法（Anaconda Prompt 里）：
    python src/01_data/dataset.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

# ===== 路径 =====
META_CSV = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")

# ===== 数据集类（套模板，不用深究）=====
class FeatureDataset(Dataset):
    """负责：根据文件名列表，一条条取出 特征张量 + 类别编号"""
    def __init__(self, feature_dir, meta_df, stem_list):
        self.feature_dir = feature_dir
        self.stems = stem_list
        # 50个类别按字母排序后编号：airplane=0, car_horn=1 ... wind=49
        cats = sorted(meta_df["category"].unique())
        self.cat2idx = {c: i for i, c in enumerate(cats)}
        # 文件名 -> 类别 的对照表
        self.label = dict(zip(
            meta_df["filename"].str.replace(".wav", "", regex=False),
            meta_df["category"]))

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        stem = self.stems[i]
        x = np.load(os.path.join(self.feature_dir, stem + ".npy"))
        x = torch.tensor(x).float().unsqueeze(0)   # (1, 128, 216) 加一个通道维
        y = self.cat2idx[self.label[stem]]
        return x, torch.tensor(y).long()


# ===== 主程序：挑折、打包、验证 =====
def main():
    meta = pd.read_csv(META_CSV)
    print(f"meta.csv 共 {len(meta)} 条")

    FOLD = 1  # 第1折做测试集，今天只用它做演示
    train_df = meta[meta["fold"] != FOLD]
    test_df  = meta[meta["fold"] == FOLD]
    print(f"第{FOLD}折：训练 {len(train_df)} 条 / 测试 {len(test_df)} 条")

    stems = train_df["filename"].str.replace(".wav", "", regex=False).tolist()
    ds = FeatureDataset(os.path.join(BASE, "features", "mel"), meta, stems)

    # 打包：每包32条，训练时打乱顺序
    loader = DataLoader(ds, batch_size=32, shuffle=True)

    # 验证：取一包看看
    x, y = next(iter(loader))
    print("一个 batch 的特征形状:", tuple(x.shape), "（应为 (32, 1, 128, 216)）")
    print("一个 batch 的标签形状:", tuple(y.shape), "（应为 (32,)）")
    print("前8个标签编号:", y[:8].tolist())
    print("完成。以后训练直接用这个 loader。")


if __name__ == "__main__":
    main()
