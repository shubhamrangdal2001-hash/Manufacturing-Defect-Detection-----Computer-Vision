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
flowchart TD
    %% ── Data Ingestion ──────────────────────────────────────────────────
    subgraph INGEST["📥  Data Ingestion"]
        direction TB
        KG["Kaggle API\nNEU Surface Defect DB"]
        INS["inspect_dataset.py\ncount images & XMLs"]
        VAL["validate_dataset.py\nannotation integrity"]
        KG --> INS --> VAL
    end

    %% ── Preprocessing & Splitting ───────────────────────────────────────
    subgraph PREP["⚙️  Preprocessing & Splitting"]
        direction TB
        CONV["prepare_yolo_dataset.py\nPascal VOC → YOLO labels"]
        SPLIT["splitter.py\n70 / 15 / 15 stratified split"]
        AUG["augmentation.py\nAlbumentations pipeline\nmosaic · flip · HSV · blur"]
        IQ["image_quality.py\nblur & exposure gate"]
        CONV --> SPLIT --> AUG
        SPLIT --> IQ
    end

    %% ── Model Training ──────────────────────────────────────────────────
    subgraph TRAIN["🧠  Model Training"]
        direction TB
        TR["trainer.py\nYOLOv8 fine-tuning\ntransfer learning"]
        TUNE["tune.py\nOptuna HPO\nlr · batch · imgsz"]
        MLF["MLflow\nexperiment tracking\nartifact storage"]
        TR -->|"mAP / loss"| MLF
        TUNE -->|"best params"| TR
    end

    %% ── Evaluation ──────────────────────────────────────────────────────
    subgraph EVAL["📊  Evaluation"]
        direction TB
        EV["evaluator.py\nmAP50 · mAP50-95\nprecision · recall"]
        EA["04_error_analysis.ipynb\nFP / FN deep-dive\nconfusion matrix"]
        BM["benchmark.py\nFPS · P95 latency\nCPU vs GPU"]
        EV --> EA
        EV --> BM
    end

    %% ── Model Export ────────────────────────────────────────────────────
    subgraph EXPORT["📦  Model Export"]
        direction LR
        EXP["exporter.py"]
        ONNX["ONNX"]
        TRT["TensorRT"]
        CML["CoreML"]
        EXP --> ONNX
        EXP --> TRT
        EXP --> CML
    end

    %% ── Serving ─────────────────────────────────────────────────────────
    subgraph SERVE["🚀  Serving"]
        direction TB
        API["FastAPI\n/predict · /predict/batch\n/health"]
        ST["Streamlit App\nimage upload · webcam\nbbox overlay"]
        RT["realtime.py\nOpenCV RTSP stream\nlive overlay"]
    end

    %% ── Monitoring ──────────────────────────────────────────────────────
    subgraph MON["🔍  Monitoring"]
        direction TB
        LAT["latency.py\nper-frame tracker"]
        DFT["drift.py\nPSI feature drift"]
        LOG["logging.py\nstructured JSON logs"]
        LAT --- DFT --- LOG
    end

    %% ── CI / DevOps ─────────────────────────────────────────────────────
    subgraph CI["🛠️  CI / DevOps"]
        direction LR
        GHA[".github/workflows/ci.yml\nruff · mypy · pytest"]
        DOC["Docker\nDockerfile + compose"]
    end

    %% ── Global flow ─────────────────────────────────────────────────────
    INGEST --> PREP
    PREP   --> TRAIN
    TRAIN  --> EVAL
    EVAL   --> EXPORT
    EXPORT --> SERVE
    SERVE  --> MON
    TRAIN  -.->|"reproducibility"| CI

    %% ── Styles ──────────────────────────────────────────────────────────
    classDef ingBox  fill:#1e3a5f,stroke:#4a9eff,color:#e8f4ff
    classDef prepBox fill:#1a3d2e,stroke:#3ddc84,color:#e8fff4
    classDef trainBox fill:#3d1f5c,stroke:#b47eff,color:#f5eeff
    classDef evalBox  fill:#3d2a00,stroke:#ffb347,color:#fff8e8
    classDef expBox   fill:#3d1010,stroke:#ff6b6b,color:#fff0f0
    classDef srvBox   fill:#0d3d3d,stroke:#00e5ff,color:#e0ffff
    classDef monBox   fill:#2d2d00,stroke:#e6e600,color:#ffffe0
    classDef ciBox    fill:#1a1a1a,stroke:#888,color:#ccc

    class INGEST ingBox
    class PREP   prepBox
    class TRAIN  trainBox
    class EVAL   evalBox
    class EXPORT expBox
    class SERVE  srvBox
    class MON    monBox
    class CI     ciBox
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
