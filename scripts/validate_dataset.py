"""Validate the raw NEU dataset and save machine-readable reports."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from defect_detection.data.validator import validate_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(PROJECT_ROOT / "data" / "raw" / "neu_surface_defect"))
    parser.add_argument("--output", default=str(PROJECT_ROOT / "reports" / "metrics"))
    args = parser.parse_args()

    summary = validate_dataset(args.root)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    json_path = output / "dataset_validation.json"
    json_path.write_text(json.dumps(summary.__dict__, indent=2), encoding="utf-8")

    csv_path = output / "dataset_validation_issues.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["severity", "code", "path", "detail"])
        writer.writeheader()
        writer.writerows(summary.issues)

    error_count = sum(issue["severity"] == "error" for issue in summary.issues)
    print(json.dumps(summary.__dict__, indent=2))
    print(f"\nSaved: {json_path}")
    print(f"Saved: {csv_path}")
    return 1 if error_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
