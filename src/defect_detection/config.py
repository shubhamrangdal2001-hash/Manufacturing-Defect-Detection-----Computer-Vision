"""YAML configuration loading with simple validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from defect_detection.utils.paths import resolve_from_root


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping.

    Decision: configurations live outside Python so interviewers can see that model
    behaviour can be changed without editing source code.
    """
    resolved = resolve_from_root(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {resolved}, got {type(data).__name__}.")
    return data


def auto_device() -> str | int:
    """Return GPU 0 when CUDA is available, otherwise return ``cpu``."""
    try:
        import torch

        return 0 if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
