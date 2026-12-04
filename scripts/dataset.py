import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

class DefectDataset(Dataset):
    def __init__(self, csv_path):
        with Path(csv_path).open(encoding="utf-8", newline="") as file:
            self.rows = list(csv.DictReader(file))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]

        image_path = Path(row["image"])
        mask_path = Path(row["mask"])

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if image.size != mask.size:
            raise ValueError(f"Размеры не совпадают: {image_path}")

        image = TF.resize(
            image, [640, 256], interpolation=InterpolationMode.BILINEAR
        )
        mask = TF.resize(
            mask, [640, 256], interpolation=InterpolationMode.NEAREST
        )

        image = np.array(image, dtype=np.float32) / 255.0
        mask = (np.array(mask) > 0).astype(np.float32)

        image = torch.from_numpy(image).permute(2, 0, 1)
        mask = torch.from_numpy(mask).unsqueeze(0)

        return image, mask

   
if __name__ == "__main__":
    dataset = DefectDataset("data/kolektor/splits/train.csv")
    loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)

    images, masks = next(iter(loader))

    print("Всего пар:", len(dataset))
    print("Изображения:", images.shape)
    print("Маски:", masks.shape)
    print("Значения масок:", torch.unique(masks))
    print("Пикселей дефекта в батче:", int(masks.sum()))

    # Проверяем первые 100 пар: есть ли среди них маски с дефектом
    checked = min(100, len(dataset))
    with_defect = 0
    total_defect_pixels = 0
    total_pixels = 0

    for i in range(len(dataset)):
        _, mask = dataset[i]
        defect_pixels = int(mask.sum())

        if defect_pixels > 0:
            with_defect += 1

        total_defect_pixels += defect_pixels
        total_pixels += mask.numel()

    print(f"Изображений с дефектом: {with_defect} из {len(dataset)}")
    print(f"Доля пикселей дефекта: {total_defect_pixels / total_pixels:.6%}")