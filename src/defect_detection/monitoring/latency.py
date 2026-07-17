"""Latency measurement utilities."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter

import numpy as np


@dataclass
class LatencyRecorder:
    """Collect timing samples and calculate production-style percentiles."""

    samples_ms: list[float] = field(default_factory=list)

    @contextmanager
    def measure(self) -> Iterator[None]:
        start = perf_counter()
        yield
        self.samples_ms.append((perf_counter() - start) * 1000.0)

    def summary(self) -> dict[str, float]:
        if not self.samples_ms:
            return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
        values = np.asarray(self.samples_ms, dtype=float)
        return {
            "count": int(values.size),
            "mean_ms": float(values.mean()),
            "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)),
            "p99_ms": float(np.percentile(values, 99)),
        }
