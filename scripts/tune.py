"""Small hardware-aware YOLO hyperparameter search.

This deliberately avoids hundreds of trials. On a GTX 1650, start with 10 short trials and
promote only the best configuration to a full run.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from defect_detection.config import auto_device  # noqa: E402
from defect_detection.models.trainer import _require_ultralytics  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--data", default=str(PROJECT_ROOT / "configs" / "data.yaml"))
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    YOLO = _require_ultralytics()
    model = YOLO(args.model)
    model.tune(
        data=args.data,
        iterations=args.iterations,
        epochs=args.epochs,
        imgsz=416,
        batch=4,
        workers=0,
        device=auto_device(),
        optimizer="AdamW",
        plots=True,
        save=True,
        val=True,
    )


if __name__ == "__main__":
    main()
