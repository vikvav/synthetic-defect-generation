from pathlib import Path
import csv
import random

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

CSV_PATH = Path("data/kolektor/splits/train.csv")
OUTPUT_DIR = Path("data/kolektor/outputs/data_check")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with CSV_PATH.open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

samples = random.Random(42).sample(rows, min(10, len(rows)))

fig, axes = plt.subplots(len(samples), 3, figsize=(12, 4 * len(samples)))
if len(samples) == 1:
    axes = np.expand_dims(axes, axis=0)

for i, row in enumerate(samples):
    image = np.array(Image.open(row["image"]).convert("RGB"))
    mask = np.array(Image.open(row["mask"]).convert("L"))
    binary_mask = mask > 0

    overlay = image.copy()
    overlay[binary_mask] = (
        0.5 * overlay[binary_mask] + 0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    axes[i, 0].imshow(image)
    axes[i, 0].set_title("Изображение")
    axes[i, 1].imshow(binary_mask, cmap="gray")
    axes[i, 1].set_title("Бинарная маска")
    axes[i, 2].imshow(overlay)
    axes[i, 2].set_title("Наложение")

    for ax in axes[i]:
        ax.axis("off")

    print(
        Path(row["image"]).name,
        "размер изображения:", image.shape,
        "размер маски:", mask.shape,
        "значения маски:", np.unique(mask)[:20],
    )

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "samples.png", dpi=150)
print(f"Сохранено: {OUTPUT_DIR / 'samples.png'}")