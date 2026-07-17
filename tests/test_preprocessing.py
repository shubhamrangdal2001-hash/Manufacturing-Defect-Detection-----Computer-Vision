import numpy as np

from defect_detection.data.preprocessing import gamma_correction, letterbox, resize_keep_aspect
from defect_detection.vision.image_quality import brightness, contrast


def test_letterbox_shape_and_ratio():
    # This temporary array is a software fixture only; model training uses no synthetic data.
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    output, ratio, padding = letterbox(image, (416, 416))
    assert output.shape == (416, 416, 3)
    assert ratio == 2.08
    assert padding == (0, 104)


def test_resize_keeps_aspect_ratio():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    output = resize_keep_aspect(image, 100)
    assert output.shape[:2] == (50, 100)


def test_quality_functions_and_gamma():
    image = np.full((20, 20, 3), 100, dtype=np.uint8)
    assert brightness(image) == 100.0
    assert contrast(image) == 0.0
    assert gamma_correction(image, 1.0).shape == image.shape
