"""OpenCV image-quality features used for EDA and drift monitoring."""

from __future__ import annotations

import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    """Convert BGR/RGB-like input to one grayscale channel."""
    if image.ndim == 2:
        return image
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError(f"Unsupported image shape: {image.shape}")
    conversion = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
    return cv2.cvtColor(image, conversion)


def brightness(image: np.ndarray) -> float:
    """Return mean grayscale intensity in [0, 255]."""
    return float(np.mean(to_gray(image)))


def contrast(image: np.ndarray) -> float:
    """Return grayscale standard deviation; larger values mean stronger contrast."""
    return float(np.std(to_gray(image)))


def blur_score(image: np.ndarray) -> float:
    """Return variance of the Laplacian; low values often indicate blur.

    This is a heuristic, not a universal threshold. Steel textures differ by class, so the
    project learns a reference distribution rather than using one magic number.
    """
    gray = to_gray(image)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def edge_density(image: np.ndarray, low: int = 50, high: int = 150) -> float:
    """Return the fraction of pixels identified as edges by Canny."""
    edges = cv2.Canny(to_gray(image), low, high)
    return float(np.count_nonzero(edges) / edges.size)
