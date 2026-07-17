"""Model export helpers."""

from __future__ import annotations

from pathlib import Path

from defect_detection.models.trainer import _require_ultralytics
from defect_detection.utils.paths import resolve_from_root


def export_model(model_path: str | Path, format_name: str = "onnx", imgsz: int = 416) -> Path:
    """Export a trained YOLO model to ONNX, TorchScript or another supported format."""
    YOLO = _require_ultralytics()
    model = YOLO(str(resolve_from_root(model_path)))
    exported = model.export(format=format_name, imgsz=imgsz, simplify=True, dynamic=False)
    return Path(exported)
