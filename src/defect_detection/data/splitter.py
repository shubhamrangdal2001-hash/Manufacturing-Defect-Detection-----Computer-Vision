"""Leakage-aware train/validation/test splitting."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Sample:
    image_path: Path
    xml_path: Path
    stratify_label: str


def split_samples(
    samples: Sequence[Sample],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Create reproducible splits while preserving the dominant class distribution.

    For NEU-DET, most images contain one defect class, so the first/primary object class is
    a practical stratification label. Multi-label industrial datasets need iterative
    stratification instead.
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-9:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
    if len(samples) < 3:
        raise ValueError("At least three samples are required for train/val/test splitting.")

    labels = [sample.stratify_label for sample in samples]
    train, remainder = train_test_split(
        list(samples),
        train_size=train_ratio,
        random_state=seed,
        stratify=labels,
    )
    remainder_labels = [sample.stratify_label for sample in remainder]
    relative_val_ratio = val_ratio / (val_ratio + test_ratio)
    val, test = train_test_split(
        remainder,
        train_size=relative_val_ratio,
        random_state=seed,
        stratify=remainder_labels,
    )
    return list(train), list(val), list(test)
