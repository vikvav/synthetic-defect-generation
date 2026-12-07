# Synthetic Defect Generation for Industrial Inspection

Исследование методов генерации синтетических данных для обнаружения дефектов промышленных изделий.

## Текущий прогресс

Реализован предварительный бейзлайн:
- датасет KolektorSDD2;
- U-Net с энкодером ResNet18, предобученным на ImageNet;
- проверка на отложенной validation-выборке.

## Структура проекта

```text
synthetic-defect-generation/
├── scripts/
│   ├── prepare_data.py                # Разбиение данных на train/val
│   ├── dataset.py                     # PyTorch Dataset для загрузки данных
│   ├── train_baseline.py              # Обучение модели (U-Net)
│   ├── evaluate_baseline.py           # Оценка метрик и подбор порога
│   └── predict_samples.py             # Визуализация предсказаний с дефектами
└── results/
    └── validation_examples/           # Примеры работы модели
```

## Установка и настройка
1. Перейдите на [официальную страницу датасета](https://www.vicos.si/resources/kolektorsdd2/) и скачайте архив в разделе **DOWNLOAD HERE**.
2. Распакуйте содержимое архива в папку `data/raw/` так, чтобы внутри находились исходные директории `train/` и `test/`:
```text
data/kolektor/
├── train/
└── test/
```
3. Создайте и активируйте виртуальное окружение:
```bash
python -m venv venv
source venv/bin/activate  # Для Linux/macOS
venv\Scripts\activate     # Для Windows
```
4. Установите необходимые библиотеки:
```bash
pip install -r requirements.txt
```
5. Запустите скрипт для создания `.csv` файлов с разбиением выборки:
```bash
python scripts/prepare_data.py
```
6. Запустите обучение модели: 
```bash
python scripts/train_baseline.py
```
7. Для рассчета метрик (Dice, IoU) на валидационной выборке и подобора оптимального порога классификации:
```bash
python scripts/evaluate_baseline.py
```
8. Для визуализации результатов (6 примеров изображений с дефектами):
```bash
python scripts/predict_samples.py
```

## Результаты
Обучение остановлено на 12 эпохе (с помощью early stopping). Лучший чекпоинт - эпоха 7:
```text

| Порог | Dice | IoU |
|-------|--------|--------|
| 0.1 | 0.5790 | 0.4075 |
| 0.2 | 0.5948 | 0.4232 |
| 0.3 | 0.6094 | 0.4382 |
| 0.4 | 0.6187 | 0.4479 |
| **0.5** | **0.6194** | **0.4486** |
| 0.6 | 0.6122 | 0.4411 |
| 0.7 | 0.6011 | 0.4297 |
| 0.8 | 0.5763 | 0.4048 |
| 0.9 | 0.5155 | 0.3472 |
```
**Итоговый бейзлайн: Dice = 0.6194, IoU = 0.4486 при пороге 0.5.**

## Примеры работы
<img width="2400" height="600" alt="image" src="https://github.com/user-attachments/assets/64c7e942-f81e-4cce-aa32-9cdfe35f29b8" />
<img width="2400" height="600" alt="image" src="https://github.com/user-attachments/assets/f98c2886-5667-42fb-80d9-98e077925a20" />
<img width="2400" height="600" alt="image" src="https://github.com/user-attachments/assets/9df0d86a-0fca-4d53-a279-aef08999ef96" />
<img width="2400" height="600" alt="image" src="https://github.com/user-attachments/assets/d0bc5e8d-dc64-4b81-ba56-bae52884a3a2" />
<img width="2400" height="600" alt="image" src="https://github.com/user-attachments/assets/e35fd16a-1543-476a-b589-7079893783ff" />
<img width="2400" height="600" alt="image" src="https://github.com/user-attachments/assets/ffc0e1b5-9cf4-4a1c-a187-4561d7d64613" />
