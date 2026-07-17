"""Real-time webcam/video inference using OpenCV."""

from pathlib import Path
import argparse
import sys
from time import perf_counter

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from defect_detection.models.predictor import DefectPredictor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="0", help="Camera index such as 0 or a video path.")
    parser.add_argument("--model", default="models/checkpoints/best.pt")
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera/video source: {args.source}")

    predictor = DefectPredictor(args.model)
    previous = perf_counter()
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        _, annotated = predictor.predict_array(frame, confidence=args.confidence)
        now = perf_counter()
        fps = 1.0 / max(now - previous, 1e-9)
        previous = now
        cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("NEU defect detection - press q to exit", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
