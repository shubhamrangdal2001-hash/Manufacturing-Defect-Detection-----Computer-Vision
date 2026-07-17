"""YOLOv8 training wrapper with optional MLflow logging."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from defect_detection.config import auto_device, load_yaml
from defect_detection.utils.paths import resolve_from_root
from defect_detection.utils.seed import set_global_seed


def _require_ultralytics():
    """Import Ultralytics lazily so data tools work before the package is installed."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is not installed. Run: pip install -r requirements.txt"
        ) from exc
    return YOLO


def _log_training_csv_to_mlflow(csv_path: Path) -> None:
    """Log numeric values from Ultralytics results.csv when MLflow is available."""
    try:
        import mlflow
    except ImportError:
        return

    if not csv_path.exists():
        return
    with csv_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return

    last = rows[-1]
    for raw_name, raw_value in last.items():
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        metric_name = raw_name.strip().replace("(", "_").replace(")", "").replace("/", "_")
        mlflow.log_metric(metric_name, value)
    mlflow.log_artifact(str(csv_path))


def train_from_config(config_path: str | Path = "configs/training.yaml") -> Path:
    """Train a YOLOv8 detector and return the best checkpoint path.

    Decision logic:
    - ``yolov8n`` is the baseline because 4 GB VRAM is limited.
    - 416 px is a safe first image size; 640 px may improve tiny defects but costs memory.
    - workers=0 avoids common Windows multiprocessing crashes.
    """
    config = load_yaml(config_path)
    seed = int(config.get("seed", 42))
    set_global_seed(seed)

    model_name = str(config.pop("model", "yolov8n.pt"))
    config["data"] = str(resolve_from_root(config.get("data", "configs/data.yaml")))
    if config.get("device") == "auto":
        config["device"] = auto_device()

    YOLO = _require_ultralytics()
    model = YOLO(model_name)

    mlflow_module = None
    try:
        import mlflow

        mlflow_module = mlflow
        mlflow.set_experiment("neu-surface-defect-detection")
    except ImportError:
        pass

    def execute_training():
        return model.train(**config)

    if mlflow_module is None:
        results = execute_training()
    else:
        with mlflow_module.start_run(run_name=str(config.get("name", model_name))):
            mlflow_module.log_params({"model": model_name, **{k: str(v) for k, v in config.items()}})
            results = execute_training()
            save_dir = Path(results.save_dir)
            _log_training_csv_to_mlflow(save_dir / "results.csv")
            for artifact_name in ["results.png", "confusion_matrix.png", "PR_curve.png", "F1_curve.png"]:
                artifact = save_dir / artifact_name
                if artifact.exists():
                    mlflow_module.log_artifact(str(artifact))

    save_dir = Path(results.save_dir)
    best = save_dir / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(f"Training finished but best checkpoint was not found at {best}")
    return best
