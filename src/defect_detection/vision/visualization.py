"""Drawing helpers for ground-truth and predicted boxes."""

from __future__ import annotations

import cv2
import numpy as np

from defect_detection.vision.bounding_boxes import BoxXYXY


def draw_box(image: np.ndarray, box: BoxXYXY, label: str, confidence: float | None = None) -> np.ndarray:
    """Return a copy of the image with one labelled rectangle."""
    output = image.copy()
    x1, y1, x2, y2 = map(round, (box.xmin, box.ymin, box.xmax, box.ymax))
    cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
    text = label if confidence is None else f"{label} {confidence:.2f}"
    cv2.putText(output, text, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
    return output
