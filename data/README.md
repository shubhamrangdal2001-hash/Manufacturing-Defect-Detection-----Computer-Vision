# Data policy

This repository intentionally does **not** contain the Kaggle images or annotations.

1. Download the exact dataset with `scripts/download_kaggle_data.py`.
2. Keep the original extraction under `data/raw/`.
3. Run `scripts/validate_dataset.py` before conversion.
4. Run `scripts/prepare_yolo_dataset.py` to create `data/processed/neu_yolo/`.

The object-detection pipeline only uses genuine bounding boxes from Pascal VOC XML files. If
those XML files are absent, conversion stops. Folder-level class names are valid for image
classification but are not enough to train a detector that localizes defects.
