"""Train YOLOv8 from the YAML configuration."""

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from defect_detection.models.trainer import train_from_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training.yaml")
    args = parser.parse_args()
    best = train_from_config(args.config)
    destination = PROJECT_ROOT / "models" / "checkpoints" / "best.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, destination)
    print(f"Best training checkpoint: {best}")
    print(f"Copied portfolio checkpoint: {destination}")


if __name__ == "__main__":
    main()
