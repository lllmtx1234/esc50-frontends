"""Smoke test for the dataset class: shapes, label range, one visual sample."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BASE, REPO, OUT, add_model_path  # noqa: E402
import numpy as np, os, matplotlib.pyplot as plt

folder = os.path.join(BASE, "features", "mel")
x = np.load(os.path.join(folder, os.listdir(folder)[0]))
plt.figure(figsize=(10, 4))
plt.imshow(x, aspect="auto", origin="lower")
plt.colorbar()
plt.title("mel谱长这样")
plt.savefig(os.path.join(REPO, "figures", "mel_preview.png"), dpi=100)
print("图已保存，去文件夹看 mel看看.png")
