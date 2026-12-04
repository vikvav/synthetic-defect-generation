from pathlib import Path
import csv

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
import segmentation_models_pytorch as smp
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

ROOT = Path(__file__).resolve().parents[1]
VAL_CSV = ROOT / "data/kolektor/splits/val.csv"
CHECKPOINT = ROOT / "outputs/baseline/best_model.pth"
OUT = ROOT / "outputs/baseline/validation_examples"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

OUT.mkdir(parents=True, exist_ok=True)

model = smp.Unet(
    encoder_name="resnet18",
    encoder_weights=None,
    in_channels=3,
    classes=1,
).to(DEVICE)

model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
model.eval()

with VAL_CSV.open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))

# Берём первые 6 validation-примеров с дефектом
selected = []
for row in rows:
    mask = np.array(Image.open(row["mask"]).convert("L"))
    if np.any(mask > 0):
        selected.append(row)
    if len(selected) == 6:
        break

for i, row in enumerate(selected):
    image = Image.open(row["image"]).convert("RGB")
    mask = Image.open(row["mask"]).convert("L")

    image = TF.resize(image, [640, 256], interpolation=InterpolationMode.BILINEAR)
    mask = TF.resize(mask, [640, 256], interpolation=InterpolationMode.NEAREST)

    image_np = np.array(image)
    mask_np = np.array(mask) > 0

    x = torch.from_numpy(image_np.astype(np.float32) / 255.0)
    x = x.permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()

    pred = prob > 0.5
    overlay = image_np.copy()
    overlay[pred] = (
        0.5 * overlay[pred] + 0.5 * np.array([255, 0, 0])
    ).astype(np.uint8)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, data, title, cmap in [
        (axes[0], image_np, "Фото", None),
        (axes[1], mask_np, "Истинная маска", "gray"),
        (axes[2], pred, "Предсказание", "gray"),
        (axes[3], overlay, "Предсказание на фото", None),
    ]:
        ax.imshow(data, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(OUT / f"3_epoch_sample_{i + 1}.png", dpi=150)
    plt.close()

print(f"Сохранено примеров: {len(selected)}")
print(f"Папка: {OUT}")