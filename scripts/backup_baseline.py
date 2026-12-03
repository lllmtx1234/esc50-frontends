# -*- coding: utf-8 -*-
"""
S0.1 基线结果备份：在跑新实验之前，把现有 results / logs / figures 复制到独立备份目录，
避免后续多种子、增强、第二数据集等新实验把旧五折预测、图表和日志覆盖掉。

用法（在仓库根目录运行）：
    python scripts/backup_baseline.py

备份位置：backup/baseline_<YYYYMMDD>/，内含复制过来的 results、logs、figures，
以及一份 BACKUP_NOTE.txt（备份时间、环境版本、现有基线基准数字）。
注意：backup/ 目录不要提交到 git（双盲仓库），仅作本机留底。
"""
import shutil
import datetime
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAMP = datetime.date.today().strftime("%Y%m%d")
BACKUP = ROOT / "backup" / f"baseline_{STAMP}"

# 旧实验产物目录：新实验最容易覆盖的就是这三处
SOURCES = ["results", "logs", "figures"]


def main():
    BACKUP.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in SOURCES:
        src = ROOT / name
        if not src.exists():
            print(f"  跳过（不存在）: {name}/")
            continue
        dst = BACKUP / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        n = sum(1 for p in dst.rglob("*") if p.is_file())
        copied.append(f"{name}/  ({n} 个文件)")

    lines = []
    lines.append(f"备份时间: {datetime.datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"平台: {platform.platform()}")
    try:
        import torch
        cuda = torch.cuda.is_available()
        dev = torch.cuda.get_device_name(0) if cuda else "CPU"
        lines.append(f"torch: {torch.__version__} | cuda: {cuda} | {dev}")
    except Exception as e:  # 备份脚本不依赖 torch，读不到也不报错
        lines.append(f"torch 读取失败: {e}")

    summary = ROOT / "results" / "summary.csv"
    lines.append("")
    lines.append("=== 现有基线基准（备份自 results/summary.csv，供新实验对照）===")
    if summary.exists():
        lines.append(summary.read_text(encoding="utf-8").strip())
    else:
        lines.append("（未找到 results/summary.csv）")

    (BACKUP / "BACKUP_NOTE.txt").write_text("\n".join(lines), encoding="utf-8")

    print("备份完成 ->", BACKUP)
    for c in copied:
        print("  已复制", c)
    print("环境与基准记录:", BACKUP / "BACKUP_NOTE.txt")


if __name__ == "__main__":
    main()
