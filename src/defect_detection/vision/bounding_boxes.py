"""Bounding-box conversion and validation.

Computer-vision theory:
Pascal VOC stores absolute corner coordinates ``(xmin, ymin, xmax, ymax)``.
YOLO stores a normalized centre point and size ``(xc, yc, width, height)``.
Normalization divides x values by image width and y values by image height, so every
number is normally between 0 and 1.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BoxXYXY:
    """An axis-aligned rectangle in absolute pixel coordinates."""

    xmin: float
    ymin: float
    xmax: float
    ymax: float

    @property
    def width(self) -> float:
        return self.xmax - self.xmin

    @property
    def height(self) -> float:
        return self.ymax - self.ymin

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)


def validate_xyxy(box: BoxXYXY, image_width: int, image_height: int) -> list[str]:
    """Return human-readable box problems; an empty list means the box is valid."""
    problems: list[str] = []
    if box.xmin < 0 or box.ymin < 0:
        problems.append("xmin/ymin must not be negative")
    if box.xmax > image_width or box.ymax > image_height:
        problems.append("box extends beyond image boundary")
    if box.xmax <= box.xmin or box.ymax <= box.ymin:
        problems.append("box must have positive width and height")
    return problems


def voc_to_yolo(box: BoxXYXY, image_width: int, image_height: int) -> tuple[float, float, float, float]:
    """Convert absolute VOC corners to normalized YOLO centre coordinates."""
    problems = validate_xyxy(box, image_width, image_height)
    if problems:
        raise ValueError("Invalid bounding box: " + "; ".join(problems))

    x_center = ((box.xmin + box.xmax) / 2.0) / image_width
    y_center = ((box.ymin + box.ymax) / 2.0) / image_height
    width = box.width / image_width
    height = box.height / image_height
    return x_center, y_center, width, height


def yolo_to_voc(
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    image_width: int,
    image_height: int,
) -> BoxXYXY:
    """Convert normalized YOLO coordinates back to absolute corners."""
    absolute_width = width * image_width
    absolute_height = height * image_height
    center_x = x_center * image_width
    center_y = y_center * image_height
    return BoxXYXY(
        xmin=center_x - absolute_width / 2.0,
        ymin=center_y - absolute_height / 2.0,
        xmax=center_x + absolute_width / 2.0,
        ymax=center_y + absolute_height / 2.0,
    )


def intersection_over_union(first: BoxXYXY, second: BoxXYXY) -> float:
    """Compute IoU = intersection area / union area.

    IoU measures localization quality. A prediction with the correct class but a badly
    placed box can still be counted as wrong when its IoU is below the evaluation threshold.
    """
    inter_xmin = max(first.xmin, second.xmin)
    inter_ymin = max(first.ymin, second.ymin)
    inter_xmax = min(first.xmax, second.xmax)
    inter_ymax = min(first.ymax, second.ymax)

    inter_width = max(0.0, inter_xmax - inter_xmin)
    inter_height = max(0.0, inter_ymax - inter_ymin)
    intersection = inter_width * inter_height
    union = first.area + second.area - intersection
    return 0.0 if union <= 0 else intersection / union
