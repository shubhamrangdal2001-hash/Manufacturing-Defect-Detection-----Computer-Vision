"""Print the discovered Kaggle folder structure before any conversion."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from defect_detection.data.loader import (  # noqa: E402
    discover_images,
    discover_xml,
    pair_images_and_xml,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(PROJECT_ROOT / "data" / "raw" / "neu_surface_defect"))
    args = parser.parse_args()
    root = Path(args.root)

    images = discover_images(root)
    xml_files = discover_xml(root)
    pairs, missing_xml, missing_images = pair_images_and_xml(root)
    suffix_counts = Counter(path.suffix.lower() for path in images)

    print(f"Root: {root.resolve()}")
    print(f"Images: {len(images)} {dict(suffix_counts)}")
    print(f"XML annotations: {len(xml_files)}")
    print(f"Image/XML pairs: {len(pairs)}")
    print(f"Images without XML: {len(missing_xml)}")
    print(f"XML without image: {len(missing_images)}")
    print("\nFirst 20 discovered files:")
    for path in sorted([*images, *xml_files])[:20]:
        print(" -", path.relative_to(root) if root in path.parents else path)

    if not pairs:
        print("\nDECISION: No real box annotations were paired. Do not invent boxes.")
        print("Check whether the archive contains Pascal VOC XML files in another subfolder.")


if __name__ == "__main__":
    main()
