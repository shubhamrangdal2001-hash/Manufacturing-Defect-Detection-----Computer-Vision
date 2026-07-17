"""Validation for real images and bounding-box annotations."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Iterable

import cv2

from defect_detection.data.loader import pair_images_and_xml, parse_voc_xml
from defect_detection.vision.bounding_boxes import validate_xyxy


@dataclass
class ValidationIssue:
    severity: str
    code: str
    path: str
    detail: str


@dataclass
class ValidationSummary:
    images_found: int
    xml_found: int
    paired_files: int
    valid_pairs: int
    class_counts: dict[str, int]
    image_shapes: dict[str, int]
    duplicate_groups: list[list[str]]
    issues: list[dict[str, str]]


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute an exact-content hash for duplicate detection."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset(root: str | Path) -> ValidationSummary:
    """Validate image decoding, pair completeness, classes, sizes, boxes and duplicates."""
    root = Path(root)
    pairs, images_without_xml, xml_without_images = pair_images_and_xml(root)
    all_images = [image for image, _ in pairs] + images_without_xml
    all_xml = list(root.rglob("*.xml"))

    issues: list[ValidationIssue] = []
    for path in images_without_xml:
        issues.append(ValidationIssue("warning", "missing_xml", str(path), "No real box annotation found."))
    for path in xml_without_images:
        issues.append(ValidationIssue("error", "missing_image", str(path), "XML has no matching image."))

    class_counts: Counter[str] = Counter()
    image_shapes: Counter[str] = Counter()
    valid_pairs = 0

    for image_path, xml_path in pairs:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            issues.append(ValidationIssue("error", "corrupt_image", str(image_path), "OpenCV could not decode the file."))
            continue

        actual_height, actual_width = image.shape[:2]
        image_shapes[f"{actual_width}x{actual_height}"] += 1
        try:
            annotation = parse_voc_xml(xml_path, image_path)
        except Exception as exc:
            issues.append(ValidationIssue("error", "invalid_xml", str(xml_path), str(exc)))
            continue

        if (annotation.width, annotation.height) != (actual_width, actual_height):
            issues.append(
                ValidationIssue(
                    "warning",
                    "size_mismatch",
                    str(xml_path),
                    f"XML={annotation.width}x{annotation.height}, actual={actual_width}x{actual_height}",
                )
            )

        pair_is_valid = True
        for obj in annotation.objects:
            class_counts[obj.class_name] += 1
            problems = validate_xyxy(obj.box, actual_width, actual_height)
            for problem in problems:
                pair_is_valid = False
                issues.append(ValidationIssue("error", "invalid_box", str(xml_path), f"{obj.class_name}: {problem}"))
        if pair_is_valid:
            valid_pairs += 1

    hash_groups: defaultdict[str, list[str]] = defaultdict(list)
    for image_path in all_images:
        try:
            hash_groups[file_sha256(image_path)].append(str(image_path))
        except OSError as exc:
            issues.append(ValidationIssue("error", "read_error", str(image_path), str(exc)))
    duplicates = [paths for paths in hash_groups.values() if len(paths) > 1]

    if not pairs:
        issues.append(
            ValidationIssue(
                "error",
                "no_detection_annotations",
                str(root),
                "No image/XML pairs were found. Do not create fake boxes; inspect the Kaggle extraction.",
            )
        )

    return ValidationSummary(
        images_found=len(all_images),
        xml_found=len(all_xml),
        paired_files=len(pairs),
        valid_pairs=valid_pairs,
        class_counts=dict(sorted(class_counts.items())),
        image_shapes=dict(sorted(image_shapes.items())),
        duplicate_groups=duplicates,
        issues=[asdict(issue) for issue in issues],
    )
