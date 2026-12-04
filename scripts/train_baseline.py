from pathlib import Path
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp

from dataset import DefectDataset


ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = ROOT / "data/kolektor/splits/train.csv"
VAL_CSV = ROOT / "data/kolektor/splits/val.csv"
OUTPUT_DIR = ROOT / "outputs/baseline"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 2
EPOCHS = 25
LEARNING_RATE = 1e-4
SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dice_score(logits, masks, threshold=0.5):
    predictions = (torch.sigmoid(logits) > threshold).float()
    intersection = (predictions * masks).sum(dim=(1, 2, 3))
    total = predictions.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
    return ((2 * intersection + 1e-7) / (total + 1e-7)).mean().item()


def main():
    set_seed(SEED)
    
    print(f"Устройство: {DEVICE}")
    if DEVICE == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_dataset = DefectDataset(TRAIN_CSV)
    val_dataset = DefectDataset(VAL_CSV)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    model = smp.Unet(
        encoder_name="resnet18",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    ).to(DEVICE)

    bce = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([10.0], device=DEVICE)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    best_val_dice = 0.0
    patience_counter = 0
    patience = 5

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss_total = 0.0

        for images, masks in train_loader:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            optimizer.zero_grad()
            logits = model(images)
            loss = bce(logits, masks)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()

            train_loss_total += loss.item()

        model.eval()
        val_loss_total = 0.0
        val_dice_total = 0.0

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(DEVICE)
                masks = masks.to(DEVICE)
                logits = model(images)

                val_loss_total += bce(logits, masks).item()
                val_dice_total += dice_score(logits, masks)

        train_loss = train_loss_total / len(train_loader)
        val_loss = val_loss_total / len(val_loader)
        val_dice = val_dice_total / len(val_loader)

        scheduler.step(val_loss)

        print(
            f"Эпоха {epoch}/{EPOCHS} | "
            f"train loss: {train_loss:.4f} | "
            f"val loss: {val_loss:.4f} | "
            f"val Dice: {val_dice:.4f}"
        )

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            patience_counter = 0
            torch.save(model.state_dict(), OUTPUT_DIR / "best_model.pth")
            print(f"Сохранён лучший checkpoint (Dice: {best_val_dice:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Ранняя остановка: Dice не улучшался {patience} эпох")
                break

    print(f"Лучший Val Dice: {best_val_dice:.4f}")
    print(f"Результаты и checkpoint: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()