"""Shared API dependencies."""

from __future__ import annotations

from fastapi import HTTPException, Request, status

from defect_detection.models.predictor import DefectPredictor


def get_predictor(request: Request) -> DefectPredictor:
    """Return the startup-loaded model or a clear 503 response."""
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not ready. Train a model and set MODEL_PATH.",
        )
    return predictor
