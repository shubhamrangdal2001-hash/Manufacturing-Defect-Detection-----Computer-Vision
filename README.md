# Manufacturing Defect Detection with YOLOv8 and OpenCV

An advanced but beginner-readable computer-vision project for detecting six steel surface defect
categories using the exact Kaggle **NEU Surface Defect Database**.

Dataset: https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database

Dataset slug: `kaustubhdikshit/neu-surface-defect-database`

> Integrity rule: this project trains object detection only from genuine XML bounding boxes.
> It never invents boxes from image-level folder labels.

## What is included

- Kaggle API downloader and structure inspector
- Image, XML, box, duplicate and class validation
- Pascal VOC XML to YOLO conversion
- Stratified 70/15/15 splitting
- OpenCV preprocessing and image-quality analysis
- YOLOv8 training, tuning, evaluation, inference and export
- Optional MLflow tracking
- FastAPI, Streamlit and real-time OpenCV applications
- Latency/drift utilities, Docker, CI and pytest
- Beginner theory, decision log and interview guide

## Recommended reading order

1. `START_HERE.md`
2. `LEARNING_GUIDE.md`
3. `DECISION_LOG.md`
4. Source code in `src/defect_detection/`
5. `INTERVIEW_GUIDE.md`

## Architecture

```mermaid
flowchart LR
    A[Kaggle NEU dataset] --> B[Inspect and validate]
    B --> C[VOC XML to YOLO]
    C --> D[70/15/15 split]
    D --> E[YOLOv8 transfer learning]
    E --> F[Validation and error analysis]
    F --> G[Test evaluation]
    G --> H[FastAPI / Streamlit / OpenCV]
    H --> I[Latency and drift monitoring]
```

## Fast execution path

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python scripts/download_kaggle_data.py
python scripts/inspect_dataset.py
python scripts/validate_dataset.py
python scripts/prepare_yolo_dataset.py
python scripts/eda.py
python scripts/train.py
python scripts/evaluate.py --split test
```

## Hardware defaults

The baseline uses YOLOv8n, 416-pixel input, batch 4 and zero DataLoader workers. These settings
are intentionally conservative for Windows, 8 GB RAM and GTX 1650 4 GB. On CUDA out-of-memory:
reduce batch to 2, then image size to 320. Do not change several variables at once.

## Dataset facts to verify locally

The public NEU database is commonly described as 1,800 grayscale 200x200 images over six classes.
The downloaded archive and its annotations remain the source of truth. `inspect_dataset.py` and
`validate_dataset.py` report the exact local counts before modelling.

## Results

No model training was run while generating this code package, because the environment had no
Kaggle credentials, downloaded dataset or Ultralytics installation. Replace placeholders only
after you execute the pipeline:

| Metric | Value |
|---|---:|
| Best model | `[BEST_MODEL]` |
| Test precision | `[TEST_PRECISION]` |
| Test recall | `[TEST_RECALL]` |
| Test mAP50 | `[TEST_MAP50]` |
| Test mAP50-95 | `[TEST_MAP50_95]` |
| P95 latency | `[P95_LATENCY_MS]` |

## Resume bullets after running

- Built an end-to-end steel-surface defect detector using PyTorch, YOLOv8 and OpenCV, converting genuine Pascal VOC annotations into a leakage-controlled YOLO dataset across six defect categories.
- Fine-tuned `[BEST_MODEL]` with transfer learning and hardware-aware augmentation, achieving `[TEST_MAP50]` mAP50 and `[TEST_MAP50_95]` mAP50-95 on an untouched test split.
- Developed FastAPI, Streamlit and real-time OpenCV inference workflows with structured bounding-box outputs and `[P95_LATENCY_MS]` ms P95 latency.
- Added dataset validation, MLflow tracking, pytest, Docker and CI checks to support reproducible experimentation and production readiness.

## Important limitations

NEU images are small and controlled compared with a real production line. Deployment requires
factory-specific images, normal/no-defect examples where applicable, camera calibration,
lighting variation, shift analysis, human review and continuous ground-truth collection.

## Licensing

Project source code is MIT licensed. The Kaggle dataset is not redistributed in this ZIP. Review the current dataset-page license and usage terms before publishing images, annotations or trained artifacts.
