from pathlib import Path
import argparse
import csv

import numpy as np
from PIL import Image


def read_mask(path: Path) -> np.ndarray:
    """Читает маску и переводит её в бинарный массив 0/1."""
    mask = np.array(Image.open(path).convert("L"))
    return (mask > 0).astype(np.uint8)


def make_overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Накладывает маску красным цветом на RGB-изображение."""
    overlay = image.copy()
    selected = mask.astype(bool)

    if selected.any():
        red = np.array([255, 0, 0], dtype=np.float32)
        overlay[selected] = (
            0.5 * overlay[selected].astype(np.float32) + 0.5 * red
        ).astype(np.uint8)

    return overlay


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default="data/kolektor/splits/val.csv",
        help="CSV с колонками image,mask",
    )
    parser.add_argument(
        "--source",
        choices=["ground_truth", "predictions"],
        default="ground_truth",
        help="ground_truth — показать истинные маски; "
             "predictions — прочитать маски модели",
    )
    parser.add_argument(
        "--pred-dir",
        default="outputs/predictions",
        help="Папка с масками модели, названными как исходное изображение",
    )
    parser.add_argument(
        "--output",
        default="outputs/visual_examples",
        help="Папка для сохранения примеров",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=0,
        help="Порог для бинаризации PNG-маски модели",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    pred_dir = Path(args.pred_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV не найден: {csv_path}")

    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    saved = 0
    missing_predictions = 0

    for row in rows:
        image_path = Path(row["image"])
        true_path = Path(row["mask"])

        if not image_path.exists():
            print(f"Пропуск: не найдено изображение {image_path}")
            continue

        image = np.array(Image.open(image_path).convert("RGB"))
        true_mask = read_mask(true_path)

        if image.shape[:2] != true_mask.shape:
            print(f"Пропуск: размеры не совпадают для {image_path.name}")
            continue

        if args.source == "ground_truth":
            shown_mask = true_mask
        else:
            # Ожидается PNG-предсказание с именем, например 10000.png
            pred_path = pred_dir / image_path.name

            if not pred_path.exists():
                missing_predictions += 1
                continue

            raw_pred = np.array(Image.open(pred_path).convert("L"))
            if raw_pred.shape != true_mask.shape:
                print(f"Пропуск: размер предсказания не совпадает: {pred_path}")
                continue

            shown_mask = (raw_pred > args.threshold).astype(np.uint8)

        # Сохраняем только непустые показанные маски
        if shown_mask.sum() == 0:
            continue

        name = image_path.stem
        overlay = make_overlay(image, shown_mask)

        Image.fromarray(image).save(output_dir / f"{name}_image.png")
        Image.fromarray(true_mask * 255).save(output_dir / f"{name}_true.png")
        Image.fromarray(shown_mask * 255).save(output_dir / f"{name}_pred.png")
        Image.fromarray(overlay).save(output_dir / f"{name}_overlay.png")

        saved += 1

    print(f"Сохранено примеров: {saved}")
    if args.source == "predictions":
        print(f"Не найдено файлов предсказаний: {missing_predictions}")
    print(f"Результаты: {output_dir.resolve()}")


if __name__ == "__main__":
    main()