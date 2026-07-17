"""Generate a compact EDA report for the raw annotated dataset."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from defect_detection.data.loader import pair_images_and_xml, parse_voc_xml  # noqa: E402
from defect_detection.vision.image_quality import blur_score, brightness, contrast  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(PROJECT_ROOT / "data" / "raw" / "neu_surface_defect"))
    parser.add_argument("--max-images", type=int, default=1800)
    args = parser.parse_args()

    output = PROJECT_ROOT / "reports" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    pairs, _, _ = pair_images_and_xml(args.root)
    if not pairs:
        print("No image/XML pairs found. Run inspect_dataset.py first.")
        return 1

    class_counts: Counter[str] = Counter()
    widths: list[int] = []
    heights: list[int] = []
    brightness_values: list[float] = []
    contrast_values: list[float] = []
    blur_values: list[float] = []
    box_areas: list[float] = []

    for image_path, xml_path in pairs[: args.max_images]:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        h, w = image.shape[:2]
        widths.append(w)
        heights.append(h)
        brightness_values.append(brightness(image))
        contrast_values.append(contrast(image))
        blur_values.append(blur_score(image))
        annotation = parse_voc_xml(xml_path, image_path)
        for obj in annotation.objects:
            class_counts[obj.class_name] += 1
            box_areas.append(obj.box.area / (w * h))

    def save_hist(values, title, xlabel, filename):
        plt.figure(figsize=(8, 5))
        plt.hist(values, bins=30)
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel("Image count")
        plt.tight_layout()
        plt.savefig(output / filename, dpi=150)
        plt.close()

    plt.figure(figsize=(9, 5))
    plt.bar(class_counts.keys(), class_counts.values())
    plt.xticks(rotation=25, ha="right")
    plt.title("Object count by defect class")
    plt.tight_layout()
    plt.savefig(output / "class_distribution.png", dpi=150)
    plt.close()

    save_hist(brightness_values, "Brightness distribution", "Mean intensity", "brightness_distribution.png")
    save_hist(contrast_values, "Contrast distribution", "Intensity standard deviation", "contrast_distribution.png")
    save_hist(blur_values, "Blur-score distribution", "Variance of Laplacian", "blur_distribution.png")
    save_hist(box_areas, "Relative bounding-box area", "Box area / image area", "box_area_distribution.png")

    summary = {
        "images_analysed": len(brightness_values),
        "class_counts": dict(class_counts),
        "image_widths": dict(Counter(widths)),
        "image_heights": dict(Counter(heights)),
        "brightness_mean": float(np.mean(brightness_values)),
        "contrast_mean": float(np.mean(contrast_values)),
        "blur_score_median": float(np.median(blur_values)),
        "relative_box_area_median": float(np.median(box_areas)),
    }
    report_path = PROJECT_ROOT / "reports" / "metrics" / "eda_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
