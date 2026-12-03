# -*- coding: utf-8 -*-
"""
Stage 3 · 特征缓存全量体检：找出缺失 / 0 字节 / 损坏的 .npy。

对照 esc50.csv 的 2000 条音频，扫描 CPS_BASE/features 下每个子目录。
两类目录用不同口径校验：
  - 频谱目录（mel*/mfcc* 等）：二维、第二维 = 216 帧；
  - 嵌入目录（yamnet 等）：只查非空、可加载，shape 由加载侧 ravel() 拉平，不做 216 帧校验。

问题分两级：
  - real    ：缺失 / 0 字节 / 加载失败 / 频谱目录 shape 异常 —— 必须修；
  - ignored ：嵌入目录的 shape 形态差异 —— 加载侧已 ravel 兼容，无需处理。

用法（仓库根目录）：
    python src/07_stage3/scan_bad_features.py
"""
import sys, os, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, META, OUT  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TARGET_FRAMES = 216
EMBED_KEYS = ("yamnet",)          # 嵌入向量目录，不做频谱帧长校验

meta = pd.read_csv(META)
stems = meta["filename"].str.replace(".wav", "", regex=False).tolist()
feat_root = BASE / "features"

if not feat_root.is_dir():
    raise FileNotFoundError(f"特征目录不存在: {feat_root}（请检查 CPS_BASE）")

rows = []
dirs = [p for p in feat_root.iterdir() if p.is_dir()]
print(f"特征根目录: {feat_root}")
print(f"发现 {len(dirs)} 个特征子目录: {[p.name for p in dirs]}\n")


def kind_of(name):
    return "embed" if any(k in name.lower() for k in EMBED_KEYS) else "spectro"


for d in dirs:
    kind = kind_of(d.name)
    files = {Path(f).stem: f for f in glob.glob(str(d / "*.npy"))}
    # 1) 缺失：meta 里有、目录里没有
    for s in stems:
        if s not in files:
            rows.append((d.name, kind, s, "missing", "meta 中有但目录里缺失", "real"))
    # 2) 逐个非空 / 可加载 / shape 校验
    for s, f in files.items():
        if os.path.getsize(f) == 0:
            rows.append((d.name, kind, s, "zero-byte", "0 bytes", "real"))
            continue
        try:
            a = np.load(f)
        except Exception as e:
            rows.append((d.name, kind, s, f"load-fail: {type(e).__name__}", str(e)[:120], "real"))
            continue
        if kind == "spectro":
            if a.ndim != 2 or a.shape[1] != TARGET_FRAMES:
                rows.append((d.name, kind, s, f"shape={a.shape}", "应为二维且第二维=216", "real"))
        else:
            # 嵌入目录：shape 仅记录，不判问题（加载侧 ravel 拉平）
            rows.append((d.name, kind, s, f"embed-shape={a.shape}", "嵌入向量，加载侧 ravel 兼容", "ignored"))

out_csv = os.path.join(str(OUT), "bad_features.csv")
os.makedirs(str(OUT), exist_ok=True)

df = pd.DataFrame(rows, columns=["feat_dir", "kind", "stem", "problem", "detail", "severity"])
real = df[df.severity == "real"]
ignored = df[df.severity == "ignored"]
df.to_csv(out_csv, index=False, encoding="utf-8-sig")

if len(real):
    print(f"⚠ 必须修复的问题文件 {len(real)} 个：")
    for _, r in real.iterrows():
        print(f"  [{r.feat_dir}] {r.stem}.npy  ->  {r.problem}  {r.detail}")
else:
    print("✅ 频谱与嵌入特征：无缺失、无 0 字节、无加载失败、频谱 shape 正确。")

if len(ignored):
    print(f"\n（可忽略 {len(ignored)} 个：嵌入目录 shape 形态差异，加载侧 ravel 已兼容，无需处理。）")

print(f"\n清单已写入: {out_csv}")
if len(real):
    print("\n修复：在仓库根目录重跑对应特征生成脚本覆盖重建（坏文件会被重写），")
    print("例如: python src/07_stage3/build_dimcurve_features.py")
