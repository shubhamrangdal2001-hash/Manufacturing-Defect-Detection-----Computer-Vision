# Start here — exact beginner workflow

You already understand machine learning, so think of this project as your familiar supervised
learning workflow with two extra ideas: **pixels are structured inputs**, and each target is a
set of labelled rectangles rather than one scalar/class.

## Phase 0 — choose the right Python version

Use Python 3.11 or 3.12. Avoid Python 3.14 for this project because computer-vision packages
may lag behind the newest Python release.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

For an NVIDIA GPU, install the PyTorch build recommended by the official PyTorch selector
before installing the remaining requirements. Verify with:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Phase 1 — Kaggle credentials and download

Create a Kaggle API token from Kaggle account settings. Place `kaggle.json` under
`%USERPROFILE%\.kaggle\kaggle.json`, or set `KAGGLE_USERNAME` and `KAGGLE_KEY`.

```powershell
python scripts/download_kaggle_data.py
python scripts/inspect_dataset.py
```

**Decision:** Continue with YOLO only when XML files pair with images. Folder names alone tell
us the image class but not where the defect is.

## Phase 2 — quality gates before modelling

```powershell
python scripts/validate_dataset.py
python scripts/eda.py
```

Read `reports/metrics/dataset_validation.json`. Fix corrupt files, missing pairs or invalid
boxes before training. This is equivalent to schema and target-quality validation in tabular ML.

## Phase 3 — convert VOC XML into YOLO labels

```powershell
python scripts/prepare_yolo_dataset.py
```

Pascal VOC target: `(xmin, ymin, xmax, ymax)` in pixels.
YOLO target: `(class_id, x_center, y_center, width, height)` normalized to `[0,1]`.

The split is 70/15/15 and stratified by primary defect class. The test split is locked until
final evaluation.

## Phase 4 — baseline first

```powershell
python scripts/train.py
```

Start with YOLOv8n, 416 px, batch 4 and workers 0. This is not because a larger model is bad;
it is because a baseline must finish reliably on 4 GB VRAM. After correctness is established,
compare YOLOv8s and 640 px one change at a time.

## Phase 5 — evaluation and decisions

```powershell
python scripts/evaluate.py --split val
python scripts/evaluate.py --split test
```

Use validation data for architecture, augmentation and threshold choices. Use the test set once
for the final unbiased estimate. Focus on mAP50-95, class AP, recall and error examples—not
classification accuracy.

## Phase 6 — inference and deployment

```powershell
python scripts/predict.py path\to\image.jpg
uvicorn api.main:app --reload
streamlit run app/streamlit_app.py
```

Swagger: `http://127.0.0.1:8000/docs`
Streamlit: normally `http://localhost:8501`

## Phase 7 — experiment tracking and export

```powershell
mlflow ui --host 127.0.0.1 --port 5000
python scripts/export_model.py --format onnx
python scripts/benchmark.py path\to\image.jpg
pytest
```

Never place unverified numbers on the resume. Replace result placeholders only after the test
run and latency benchmark have produced saved JSON reports.
