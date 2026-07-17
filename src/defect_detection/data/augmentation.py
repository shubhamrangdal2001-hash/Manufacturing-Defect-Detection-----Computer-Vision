"""Optional Albumentations pipeline for visual experiments.

Ultralytics already performs training-time augmentation. This module is mainly for
previewing transformations and testing whether a preprocessing idea is physically sensible.
"""

from __future__ import annotations


def build_detection_augmentation():
    """Return a moderate box-aware augmentation pipeline.

    The import is intentionally local so basic dataset validation works before optional
    augmentation dependencies are installed.
    """
    try:
        import albumentations as A
    except ImportError as exc:
        raise RuntimeError("Install albumentations to use augmentation previews.") from exc

    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.Affine(scale=(0.9, 1.1), translate_percent=(-0.05, 0.05), rotate=(-5, 5), p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.4),
            A.GaussNoise(p=0.15),
            A.OneOf([A.GaussianBlur(blur_limit=3), A.CLAHE(clip_limit=2.0)], p=0.2),
            A.CoarseDropout(num_holes_range=(1, 3), hole_height_range=(0.02, 0.08), hole_width_range=(0.02, 0.08), p=0.1),
        ],
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels"], min_visibility=0.25),
    )
