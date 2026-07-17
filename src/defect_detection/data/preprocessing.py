"""Reusable OpenCV preprocessing functions.

Important decision:
Preprocessing is available for controlled experiments, but the training pipeline does not
blindly apply every filter. Aggressive denoising can erase tiny scratches, while sharpening
can create false defect-like edges. We compare variants and keep only changes supported by
validation metrics.
"""

from __future__ import annotations

import cv2
import numpy as np


def read_image(path: str) -> np.ndarray:
    """Read an image as BGR and fail clearly when OpenCV cannot decode it."""
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert OpenCV's BGR channel order to the RGB order used by plots/web apps."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resize_keep_aspect(image: np.ndarray, max_size: int) -> np.ndarray:
    """Resize so the longest side equals ``max_size`` without stretching the image."""
    height, width = image.shape[:2]
    scale = max_size / max(height, width)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)


def letterbox(
    image: np.ndarray,
    target_size: tuple[int, int] = (640, 640),
    pad_value: int = 114,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize with preserved aspect ratio and pad remaining space.

    Returns the padded image, scale ratio, and ``(pad_x, pad_y)``. Object detectors use
    letterboxing because ordinary resize can distort a long scratch into a different shape.
    """
    target_width, target_height = target_size
    height, width = image.shape[:2]
    scale = min(target_width / width, target_height / height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)

    pad_x = (target_width - resized_width) // 2
    pad_y = (target_height - resized_height) // 2
    canvas = np.full((target_height, target_width, 3), pad_value, dtype=image.dtype)
    canvas[pad_y : pad_y + resized_height, pad_x : pad_x + resized_width] = resized
    return canvas, scale, (pad_x, pad_y)


def clahe(image: np.ndarray, clip_limit: float = 2.0, grid_size: int = 8) -> np.ndarray:
    """Improve local contrast using CLAHE on the luminance channel."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    enhancer = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
    enhanced = enhancer.apply(lightness)
    return cv2.cvtColor(cv2.merge((enhanced, a_channel, b_channel)), cv2.COLOR_LAB2BGR)


def histogram_equalization(image: np.ndarray) -> np.ndarray:
    """Apply global histogram equalization to luminance."""
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def gaussian_blur(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Reduce Gaussian-like noise, at the risk of softening small defects."""
    if kernel_size % 2 == 0:
        raise ValueError("Gaussian kernel_size must be odd.")
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def median_blur(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Reduce salt-and-pepper noise while preserving some edges."""
    if kernel_size % 2 == 0:
        raise ValueError("Median kernel_size must be odd.")
    return cv2.medianBlur(image, kernel_size)


def bilateral_filter(image: np.ndarray, diameter: int = 5) -> np.ndarray:
    """Smooth similar pixels while preserving edges better than ordinary blur."""
    return cv2.bilateralFilter(image, diameter, sigmaColor=50, sigmaSpace=50)


def sharpen(image: np.ndarray) -> np.ndarray:
    """Emphasize local edges with a small convolution kernel."""
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(image, -1, kernel)


def gamma_correction(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Adjust brightness non-linearly; gamma < 1 brightens and gamma > 1 darkens."""
    if gamma <= 0:
        raise ValueError("gamma must be greater than zero")
    table = np.array([((value / 255.0) ** gamma) * 255 for value in range(256)]).astype("uint8")
    return cv2.LUT(image, table)


def canny_edges(image: np.ndarray, low: int = 50, high: int = 150) -> np.ndarray:
    """Find strong intensity boundaries after converting to grayscale."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(gray, low, high)


def morphology_open(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Remove isolated foreground noise by erosion followed by dilation."""
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def morphology_close(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Fill small holes by dilation followed by erosion."""
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
