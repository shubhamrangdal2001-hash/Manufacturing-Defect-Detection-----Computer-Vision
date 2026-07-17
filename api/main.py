"""FastAPI service for manufacturing-defect detection."""

from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from api.dependencies import get_predictor
from api.schemas import PredictionResponse
from defect_detection.models.predictor import DefectPredictor
from defect_detection.utils.paths import resolve_from_root

REQUESTS = Counter("defect_api_requests_total", "Total prediction requests", ["status"])
LATENCY = Histogram("defect_api_latency_seconds", "Prediction request latency")
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/bmp", "image/tiff"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once when the process starts rather than for every image."""
    model_path = resolve_from_root(os.getenv("MODEL_PATH", "models/checkpoints/best.pt"))
    app.state.predictor = None
    app.state.model_error = None
    if model_path.exists():
        try:
            app.state.predictor = DefectPredictor(model_path)
        except Exception as exc:  # Keep health endpoint available for diagnosis.
            app.state.model_error = str(exc)
    yield


app = FastAPI(
    title="Manufacturing Defect Detection API",
    version="0.1.0",
    description="YOLOv8 inference service for genuine NEU steel-surface defect images.",
    lifespan=lifespan,
)


@app.get("/")
def root() -> dict[str, str]:
    return {"service": "manufacturing-defect-detection", "docs": "/docs"}


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness means the web process itself is responding."""
    return {"status": "alive"}


@app.get("/ready")
def ready() -> dict[str, str | None]:
    """Readiness means a trained model has been loaded and predictions can be served."""
    if app.state.predictor is None:
        raise HTTPException(status_code=503, detail=app.state.model_error or "Model checkpoint is unavailable.")
    return {"status": "ready", "model": str(app.state.predictor.model_path)}


@app.get("/model-info")
def model_info(predictor: DefectPredictor = Depends(get_predictor)) -> dict[str, str | int]:
    return {"model_path": str(predictor.model_path), "image_size": predictor.imgsz, "device": str(predictor.device)}


@app.post("/predict", response_model=PredictionResponse)
def predict(
    file: UploadFile = File(...),
    confidence: float = 0.25,
    iou: float = 0.45,
    predictor: DefectPredictor = Depends(get_predictor),
) -> dict:
    """Detect defects in one uploaded image."""
    request_id = str(uuid4())
    max_bytes = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        REQUESTS.labels(status="invalid_type").inc()
        raise HTTPException(status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail="Unsupported image type.")
    if not 0.0 <= confidence <= 1.0 or not 0.0 <= iou <= 1.0:
        raise HTTPException(status_code=422, detail="confidence and iou must be between 0 and 1")

    content = file.file.read(max_bytes + 1)
    if len(content) > max_bytes:
        REQUESTS.labels(status="too_large").inc()
        raise HTTPException(status_code=413, detail="Uploaded image is too large.")

    start = perf_counter()
    try:
        image = predictor.decode_image_bytes(content)
        prediction, _ = predictor.predict_array(image, file.filename or "upload", confidence, iou)
    except ValueError as exc:
        REQUESTS.labels(status="invalid_image").inc()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        LATENCY.observe(perf_counter() - start)

    REQUESTS.labels(status="success").inc()
    return {"request_id": request_id, **prediction.to_dict()}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest().decode("utf-8"), media_type=CONTENT_TYPE_LATEST)
