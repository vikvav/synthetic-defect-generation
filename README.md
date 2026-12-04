# Synthetic Defect Generation for Industrial Inspection

Исследование методов генерации синтетических данных для обнаружения дефектов промышленных изделий.

## Текущий прогресс

Реализован предварительный бейзлайн:
- датасет KolektorSDD2;
- U-Net с энкодером ResNet18, предобученным на ImageNet;
- проверка на отложенной validation-выборке.

## Структура проекта

synthetic-defect-generation/
├── scripts/
│   ├── prepare_data.py                # Разбиение данных на train/val
│   ├── dataset.py                     # PyTorch Dataset для загрузки данных
│   ├── train_baseline.py              # Обучение модели (U-Net)
│   ├── evaluate_baseline.py           # Оценка метрик и подбор порога
│   ├── predict_samples.py             # Визуализация предсказаний с дефектами
|
└── results/
    └── validation_exaples/            # Примеры работы модели
project/
│── src/            # исходный код
│── tests/          # тесты
│── docs/           # документация
│── requirements.txt (или package.json)
│── README.md
│── LICENSE
