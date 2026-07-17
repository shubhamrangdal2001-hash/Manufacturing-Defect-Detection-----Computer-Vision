"""Measure warm inference latency and production percentiles."""

from pathlib import Path
import argparse
import json
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from defect_detection.models.predictor import DefectPredictor  # noqa: E402
from defect_detection.monitoring.latency import LatencyRecorder  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--model", default="models/checkpoints/best.pt")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()

    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read {args.image}")
    predictor = DefectPredictor(args.model)

    for _ in range(args.warmup):
        predictor.predict_array(image)

    recorder = LatencyRecorder()
    for _ in range(args.runs):
        with recorder.measure():
            predictor.predict_array(image)

    summary = recorder.summary()
    summary["throughput_images_per_second"] = 1000.0 / summary["mean_ms"] if summary["mean_ms"] else 0.0
    output = PROJECT_ROOT / "reports" / "metrics" / "latency_benchmark.json"
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
