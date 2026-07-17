"""Run single-image inference and save JSON plus an annotated image."""

import argparse
import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from defect_detection.models.predictor import DefectPredictor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--model", default="models/checkpoints/best.pt")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    args = parser.parse_args()

    predictor = DefectPredictor(args.model)
    prediction, annotated = predictor.predict_path(args.image, args.confidence, args.iou)
    output = PROJECT_ROOT / "reports" / "predictions"
    output.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    cv2.imwrite(str(output / f"{stem}_annotated.jpg"), annotated)
    (output / f"{stem}.json").write_text(json.dumps(prediction.to_dict(), indent=2), encoding="utf-8")
    print(json.dumps(prediction.to_dict(), indent=2))


if __name__ == "__main__":
    main()
