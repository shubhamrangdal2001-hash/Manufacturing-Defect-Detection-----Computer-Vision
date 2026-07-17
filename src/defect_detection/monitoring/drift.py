"""Simple input and prediction drift statistics."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DistributionComparison:
    reference_mean: float
    current_mean: float
    standardized_shift: float


def standardized_mean_shift(reference: list[float], current: list[float]) -> DistributionComparison:
    """Measure mean movement in reference standard-deviation units.

    This detects a possible input shift, not concept drift. Concept drift requires labels
    showing that the relationship between images and true defects has changed.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("reference and current values must be non-empty")
    ref_std = float(ref.std())
    shift = 0.0 if ref_std == 0 else float((cur.mean() - ref.mean()) / ref_std)
    return DistributionComparison(float(ref.mean()), float(cur.mean()), shift)


def class_distribution(labels: list[str]) -> dict[str, float]:
    """Return normalized class frequencies."""
    counts = Counter(labels)
    total = sum(counts.values())
    return {name: count / total for name, count in sorted(counts.items())} if total else {}
