"""YOLOv8 evaluation and metric serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from defect_detection.config import auto_device
from defect_detection.models.trainer import _require_ultralytics
from defect_detection.utils.paths import ensure_directory, resolve_from_root


def evaluate_model(
    model_path: str | Path,
    data_yaml: str | Path = "configs/data.yaml",
    split: str = "test",
    imgsz: int = 416,
    batch: int = 4,
) -> dict[str, Any]:
    """Evaluate the detector on validation or untouched test data."""
    YOLO = _require_ultralytics()
    model = YOLO(str(resolve_from_root(model_path)))
    metrics = model.val(
        data=str(resolve_from_root(data_yaml)),
        split=split,
        imgsz=imgsz,
        batch=batch,
        workers=0,
        device=auto_device(),
        plots=True,
        save_json=True,
    )

    # Ultralytics exposes aggregate detection metrics through metrics.box.
    result = {
        "split": split,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "per_class_map50_95": [float(value) for value in metrics.box.maps],
        "speed_ms": {key: float(value) for key, value in metrics.speed.items()},
        "save_dir": str(metrics.save_dir),
    }
    output_dir = ensure_directory("reports/metrics")
    output_path = output_dir / f"{split}_metrics.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
