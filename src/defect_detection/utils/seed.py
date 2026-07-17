"""Reproducibility utilities."""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch when PyTorch is available.

    A fixed seed makes dataset splitting and most training choices repeatable.
    GPU kernels can still have small numerical differences across hardware versions.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        # Dataset inspection should still work before PyTorch is installed.
        pass
