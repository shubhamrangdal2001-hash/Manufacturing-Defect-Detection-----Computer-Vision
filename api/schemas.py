"""Pydantic response schemas shown in FastAPI's Swagger documentation."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DetectionResponse(BaseModel):
    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_xyxy: tuple[float, float, float, float]


class PredictionResponse(BaseModel):
    request_id: str
    image_name: str
    image_width: int
    image_height: int
    detections: list[DetectionResponse]
    latency_ms: dict[str, float]
