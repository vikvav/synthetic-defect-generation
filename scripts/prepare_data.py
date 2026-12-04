from pathlib import Path
import random
import csv

DATA_DIR = Path("data/kolektor")
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"

VAL_FRACTION = 0.2
SEED = 42


def find_pairs(folder: Path):
    pairs = []

    for image_path in sorted(folder.glob("*.png")):
        if image_path.stem.endswith("_GT"):
            continue

        mask_path = image_path.with_name(f"{image_path.stem}_GT.png")
        if mask_path.exists():
            pairs.append((image_path, mask_path))
        else:
            print(f"Нет маски для изображения: {image_path}")

    return pairs


def main():
    pairs = find_pairs(TRAIN_DIR)
    random.Random(SEED).shuffle(pairs)

    val_count = max(1, round(len(pairs) * VAL_FRACTION))
    val_pairs = pairs[:val_count]
    train_pairs = pairs[val_count:]

    output_dir = DATA_DIR / "splits"
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, split_pairs in (
        ("train.csv", train_pairs),
        ("val.csv", val_pairs),
    ):
        with (output_dir / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["image", "mask"])
            for image_path, mask_path in split_pairs:
                writer.writerow([image_path.as_posix(), mask_path.as_posix()])

    print(f"Найдено пар: {len(pairs)}")
    print(f"Train: {len(train_pairs)}")
    print(f"Validation: {len(val_pairs)}")
    print(f"Файлы разбиения сохранены в: {output_dir.resolve()}")

    if TEST_DIR.exists():
        test_pairs = find_pairs(TEST_DIR)
        print(f"Тест-пар найдено: {len(test_pairs)}")

if __name__ == "__main__":
    main()
