"""Interactive Streamlit dashboard for interview demonstrations."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from defect_detection.data.preprocessing import bgr_to_rgb, clahe  # noqa: E402
from defect_detection.models.predictor import DefectPredictor  # noqa: E402

st.set_page_config(page_title="Manufacturing Defect Detection", layout="wide")
st.title("Manufacturing Defect Detection — NEU + YOLOv8")
st.caption("Upload a genuine steel-surface image and inspect boxes, classes, confidence and latency.")

model_path = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "models" / "checkpoints" / "best.pt"))
confidence = st.sidebar.slider("Confidence threshold", 0.0, 1.0, 0.25, 0.01)
iou = st.sidebar.slider("NMS IoU threshold", 0.0, 1.0, 0.45, 0.01)
compare_clahe = st.sidebar.checkbox("Compare CLAHE preprocessing", value=False)


@st.cache_resource
def load_predictor(path: str) -> DefectPredictor:
    return DefectPredictor(path)


if not model_path.exists():
    st.warning("No trained model found. Complete dataset preparation and training first.")
    st.code("python scripts/train.py")
    st.stop()

predictor = load_predictor(str(model_path))
upload = st.file_uploader("Upload JPG, PNG, BMP or TIFF", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
if upload:
    content = upload.getvalue()
    image = predictor.decode_image_bytes(content)
    prediction, annotated = predictor.predict_array(image, upload.name, confidence, iou)

    original_column, result_column = st.columns(2)
    with original_column:
        st.subheader("Original")
        st.image(bgr_to_rgb(image), use_container_width=True)
    with result_column:
        st.subheader("YOLOv8 detections")
        st.image(bgr_to_rgb(annotated), use_container_width=True)

    if compare_clahe:
        st.subheader("Controlled preprocessing comparison")
        enhanced = clahe(image)
        st.image(bgr_to_rgb(enhanced), caption="CLAHE changes local contrast; keep it only if validation mAP improves.")

    rows = [
        {
            "class": detection.class_name,
            "confidence": round(detection.confidence, 4),
            "x1": round(detection.bbox_xyxy[0], 1),
            "y1": round(detection.bbox_xyxy[1], 1),
            "x2": round(detection.bbox_xyxy[2], 1),
            "y2": round(detection.bbox_xyxy[3], 1),
        }
        for detection in prediction.detections
    ]
    st.subheader("Structured result")
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    st.json(prediction.latency_ms)

    ok, encoded = cv2.imencode(".jpg", annotated)
    if ok:
        st.download_button("Download annotated image", encoded.tobytes(), "annotated.jpg", "image/jpeg")
