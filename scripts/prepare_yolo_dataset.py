"""Convert genuine Pascal VOC XML annotations into YOLO text labels.

This script performs the most important integrity decision in the project: it converts only
real boxes already present in XML. It never treats a whole 200x200 image as one fake box.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import shutil
import sys

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from defect_detection.data.loader import pair_images_and_xml, parse_voc_xml  # noqa: E402
from defect_detection.data.splitter import Sample, split_samples  # noqa: E402
from defect_detection.vision.bounding_boxes import voc_to_yolo  # noqa: E402


def safe_class_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "-")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=str(PROJECT_ROOT / "data" / "raw" / "neu_surface_defect"))
    parser.add_argument("--output", default=str(PROJECT_ROOT / "data" / "processed" / "neu_yolo"))
    parser.add_argument("--data-yaml", default=str(PROJECT_ROOT / "configs" / "data.yaml"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_root = Path(args.raw)
    output_root = Path(args.output)
    pairs, missing_xml, _ = pair_images_and_xml(raw_root)
    if not pairs:
        print("ERROR: No image/XML pairs found. Object detection requires genuine boxes.")
        return 1
    if missing_xml:
        print(f"WARNING: {len(missing_xml)} images have no XML and will not be used for detection.")

    parsed = [parse_voc_xml(xml, image) for image, xml in pairs]
    class_names = sorted({safe_class_name(obj.class_name) for ann in parsed for obj in ann.objects})
    class_to_id = {name: index for index, name in enumerate(class_names)}

    samples = [
        Sample(
            image_path=ann.image_path,
            xml_path=ann.xml_path,
            stratify_label=safe_class_name(ann.objects[0].class_name),
        )
        for ann in parsed
    ]
    train, val, test = split_samples(samples, seed=args.seed)
    split_map = {"train": train, "val": val, "test": test}

    if output_root.exists():
        shutil.rmtree(output_root)
    for split_name in split_map:
        (output_root / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, str]] = []
    for split_name, split_samples_list in split_map.items():
        for sample in split_samples_list:
            annotation = parse_voc_xml(sample.xml_path, sample.image_path)
            target_image = output_root / "images" / split_name / sample.image_path.name
            target_label = output_root / "labels" / split_name / f"{sample.image_path.stem}.txt"
            shutil.copy2(sample.image_path, target_image)

            lines: list[str] = []
            for obj in annotation.objects:
                class_name = safe_class_name(obj.class_name)
                x_center, y_center, width, height = voc_to_yolo(obj.box, annotation.width, annotation.height)
                lines.append(
                    f"{class_to_id[class_name]} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
                )
            target_label.write_text("\n".join(lines) + "\n", encoding="utf-8")
            manifest_rows.append(
                {
                    "split": split_name,
                    "image": str(sample.image_path),
                    "xml": str(sample.xml_path),
                    "primary_class": sample.stratify_label,
                }
            )

    manifest_path = PROJECT_ROOT / "data" / "splits" / "manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_rows[0].keys())
        writer.writeheader()
        writer.writerows(manifest_rows)

    data_yaml = {
        "path": str(output_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {index: name for name, index in class_to_id.items()},
    }
    Path(args.data_yaml).write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    print(f"Classes: {class_to_id}")
    print(f"Split sizes: train={len(train)}, val={len(val)}, test={len(test)}")
    print(f"YOLO dataset: {output_root.resolve()}")
    print(f"Config: {Path(args.data_yaml).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
