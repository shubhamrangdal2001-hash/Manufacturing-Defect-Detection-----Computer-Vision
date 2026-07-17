"""Evaluate a trained model on validation or test data."""

from pathlib import Path
import argparse
import json
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from defect_detection.models.evaluator import evaluate_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/checkpoints/best.pt")
    parser.add_argument("--data", default="configs/data.yaml")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    metrics = evaluate_model(args.model, args.data, args.split, args.imgsz, args.batch)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
