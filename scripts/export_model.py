"""Export a trained checkpoint to ONNX or TorchScript."""

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from defect_detection.models.exporter import export_model  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/checkpoints/best.pt")
    parser.add_argument("--format", choices=["onnx", "torchscript", "openvino"], default="onnx")
    parser.add_argument("--imgsz", type=int, default=416)
    args = parser.parse_args()
    exported = export_model(args.model, args.format, args.imgsz)
    target_dir = PROJECT_ROOT / "models" / "exported"
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / exported.name
    shutil.copy2(exported, target)
    print(f"Exported model: {target}")


if __name__ == "__main__":
    main()
