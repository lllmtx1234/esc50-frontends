# -*- coding: utf-8 -*-
"""
Verify the official ESC-50 five-fold split and dump the per-fold file lists.
Step: 按 ESC-50 官方五折拆分训练/测试文件列表
用法：先激活环境 conda activate base，再运行
    python split_folds.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import os
import pandas as pd

# meta.csv 路径（解压后的 ESC-50-master 目录）
META_CSV = os.path.join(BASE, "ESC-50-master", "meta", "esc50.csv")

if not os.path.exists(META_CSV):
    raise FileNotFoundError(f"找不到 meta.csv：{META_CSV}\n请先确认 ESC-50 已下载并解压到 {BASE} 下")

# 1) 读取 meta.csv，看懂结构
meta = pd.read_csv(META_CSV)
print("===== 数据结构 =====")
print(meta.head())
print(f"\n总条数: {len(meta)}，类别数: {meta['category'].nunique()}，每类条数: {meta.groupby('category').size().unique()}")

# 2) 检查官方五折：每折 400 条，类别均衡
print("\n===== 每折条数（应为 400/折，共 5 折）=====")
print(meta["fold"].value_counts().sort_index())

# 3) 按官方五折拆分：测试 = 该折，训练 = 其余 4 折
out_dir = os.path.join(BASE, "folds")
os.makedirs(out_dir, exist_ok=True)
print("\n===== 五折拆分结果 =====")
for k in range(1, 6):
    test = meta[meta["fold"] == k]
    train = meta[meta["fold"] != k]
    test.to_csv(os.path.join(out_dir, f"fold{k}_test.csv"), index=False)
    train.to_csv(os.path.join(out_dir, f"fold{k}_train.csv"), index=False)
    print(f"Fold {k}: 训练 {len(train)} 条 / 测试 {len(test)} 条 -> 已保存到 {out_dir}")

# 4) 校验：测试集每类 8 条（50 类 × 8 = 400）
print("\n===== 校验：Fold 1 测试集各类条数（应为 8/类）=====")
test1 = pd.read_csv(os.path.join(out_dir, "fold1_test.csv"))
print(test1["category"].value_counts().sort_index())

print("\n完成！五折文件已生成，可交给后续训练使用。")
