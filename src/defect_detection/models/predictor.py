"""Structured inference wrapper for images, APIs and dashboards."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from defect_detection.config import auto_device
from defect_detection.models.trainer import _require_ultralytics
from defect_detection.utils.paths import resolve_from_root


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


@dataclass
class Prediction:
    image_name: str
    image_width: int
    image_height: int
    detections: list[Detection]
    latency_ms: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


class DefectPredictor:
    """Load a trained detector once and reuse it for multiple requests."""

    def __init__(self, model_path: str | Path, imgsz: int = 416) -> None:
        path = resolve_from_root(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {path}")
        YOLO = _require_ultralytics()
        self.model = YOLO(str(path))
        self.imgsz = imgsz
        self.device = auto_device()
        self.model_path = path

    @staticmethod
    def decode_image_bytes(content: bytes) -> np.ndarray:
        """Decode uploaded bytes into a BGR image."""
        array = np.frombuffer(content, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Uploaded file is not a valid decodable image.")
        return image

    def predict_array(
        self,
        image: np.ndarray,
        image_name: str = "image",
        confidence: float = 0.25,
        iou: float = 0.45,
    ) -> tuple[Prediction, np.ndarray]:
        """Predict defects and return structured output plus an annotated BGR image."""
        if image is None or image.size == 0:
            raise ValueError("Input image is empty.")

        total_start = perf_counter()
        height, width = image.shape[:2]

        inference_start = perf_counter()
        results = self.model.predict(
            source=image,
            conf=confidence,
            iou=iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        inference_ms = (perf_counter() - inference_start) * 1000.0

        post_start = perf_counter()
        result = results[0]
        detections: list[Detection] = []
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                xyxy = tuple(float(value) for value in box.xyxy[0].tolist())
                detections.append(
                    Detection(
                        class_id=class_id,
                        class_name=str(result.names[class_id]),
                        confidence=float(box.conf.item()),
                        bbox_xyxy=xyxy,
                    )
                )
        annotated = result.plot()
        post_ms = (perf_counter() - post_start) * 1000.0
        total_ms = (perf_counter() - total_start) * 1000.0

        prediction = Prediction(
            image_name=image_name,
            image_width=width,
            image_height=height,
            detections=detections,
            latency_ms={
                "inference": inference_ms,
                "postprocessing": post_ms,
                "total": total_ms,
            },
        )
        return prediction, annotated

    def predict_path(
        self,
        image_path: str | Path,
        confidence: float = 0.25,
        iou: float = 0.45,
    ) -> tuple[Prediction, np.ndarray]:
        path = resolve_from_root(image_path)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode image: {path}")
        return self.predict_array(image, path.name, confidence, iou)
