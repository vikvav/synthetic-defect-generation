from pathlib import Path
import csv

import numpy as np
import torch
import segmentation_models_pytorch as smp
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode


ROOT = Path(__file__).resolve().parents[1]
VAL_CSV = ROOT / "data/kolektor/splits/val.csv"
CHECKPOINT = ROOT / "outputs/baseline/best_model.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def load_pairs(csv_path):
    with csv_path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def main():
    model = smp.Unet(
        encoder_name="resnet18",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    ).to(DEVICE)

    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    model.eval()

    pairs = load_pairs(VAL_CSV)
    totals = {
        threshold: {"intersection": 0, "pred": 0, "target": 0}
        for threshold in THRESHOLDS
    }

    for row in pairs:
        image = Image.open(row["image"]).convert("RGB")
        mask = Image.open(row["mask"]).convert("L")

        image = TF.resize(
            image, [640, 256], interpolation=InterpolationMode.BILINEAR
        )
        mask = TF.resize(
            mask, [640, 256], interpolation=InterpolationMode.NEAREST
        )

        image_np = np.asarray(image, dtype=np.float32) / 255.0
        target = np.asarray(mask) > 0

        x = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            probability = torch.sigmoid(model(x))[0, 0].cpu().numpy()

        for threshold in THRESHOLDS:
            pred = probability > threshold
            totals[threshold]["intersection"] += int(np.logical_and(pred, target).sum())
            totals[threshold]["pred"] += int(pred.sum())
            totals[threshold]["target"] += int(target.sum())

    print(f"Оценено изображений: {len(pairs)}")
    print("Порог | Dice | IoU")

    for threshold in THRESHOLDS:
        values = totals[threshold]
        intersection = values["intersection"]
        pred_count = values["pred"]
        target_count = values["target"]

        dice = (2 * intersection) / (pred_count + target_count + 1e-8)
        iou = intersection / (pred_count + target_count - intersection + 1e-8)

        print(f"{threshold:.1f} | {dice:.4f} | {iou:.4f}")


if __name__ == "__main__":
    main()