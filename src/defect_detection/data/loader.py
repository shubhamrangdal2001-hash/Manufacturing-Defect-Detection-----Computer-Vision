"""Dataset discovery and Pascal VOC XML parsing.

The Kaggle copy has appeared in more than one folder layout over time. Instead of assuming
one exact path, this module recursively discovers images and XML files and pairs them by
filename stem. This makes the project resilient without changing the labels.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from defect_detection.utils.exceptions import AnnotationError
from defect_detection.vision.bounding_boxes import BoxXYXY

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class ObjectAnnotation:
    class_name: str
    box: BoxXYXY


@dataclass(frozen=True)
class ImageAnnotation:
    image_path: Path
    xml_path: Path
    width: int
    height: int
    objects: tuple[ObjectAnnotation, ...]


def discover_images(root: str | Path) -> list[Path]:
    """Recursively find supported image files."""
    root_path = Path(root)
    return sorted(path for path in root_path.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)


def discover_xml(root: str | Path) -> list[Path]:
    """Recursively find Pascal VOC XML annotation files."""
    return sorted(Path(root).rglob("*.xml"))


def build_stem_index(paths: list[Path]) -> dict[str, list[Path]]:
    """Map lowercase filename stems to all matching paths."""
    index: dict[str, list[Path]] = {}
    for path in paths:
        index.setdefault(path.stem.lower(), []).append(path)
    return index


def pair_images_and_xml(root: str | Path) -> tuple[list[tuple[Path, Path]], list[Path], list[Path]]:
    """Pair images and XML files by stem.

    Returns ``(pairs, images_without_xml, xml_without_images)``. When duplicate stems exist,
    the closest path by shared parent components is selected.
    """
    images = discover_images(root)
    xml_files = discover_xml(root)
    image_index = build_stem_index(images)
    xml_index = build_stem_index(xml_files)

    pairs: list[tuple[Path, Path]] = []
    missing_xml: list[Path] = []
    used_xml: set[Path] = set()

    for image in images:
        candidates = xml_index.get(image.stem.lower(), [])
        if not candidates:
            missing_xml.append(image)
            continue
        # Prefer an annotation near the image in the directory tree.
        selected = max(candidates, key=lambda p: len(set(p.parents) & set(image.parents)))
        pairs.append((image, selected))
        used_xml.add(selected)

    missing_images = [xml for xml in xml_files if xml not in used_xml and xml.stem.lower() not in image_index]
    return pairs, missing_xml, missing_images


def parse_voc_xml(xml_path: str | Path, image_path: str | Path | None = None) -> ImageAnnotation:
    """Parse one Pascal VOC XML file into typed Python objects."""
    xml_path = Path(xml_path)
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError as exc:
        raise AnnotationError(f"Malformed XML {xml_path}: {exc}") from exc

    size_node = root.find("size")
    if size_node is None:
        raise AnnotationError(f"Missing <size> in {xml_path}")

    try:
        width = int(float(size_node.findtext("width", "0")))
        height = int(float(size_node.findtext("height", "0")))
    except ValueError as exc:
        raise AnnotationError(f"Non-numeric image size in {xml_path}") from exc

    if width <= 0 or height <= 0:
        raise AnnotationError(f"Invalid image size {width}x{height} in {xml_path}")

    objects: list[ObjectAnnotation] = []
    for object_node in root.findall("object"):
        class_name = (object_node.findtext("name") or "").strip()
        box_node = object_node.find("bndbox")
        if not class_name or box_node is None:
            raise AnnotationError(f"Object missing class name or bounding box in {xml_path}")
        try:
            box = BoxXYXY(
                xmin=float(box_node.findtext("xmin", "nan")),
                ymin=float(box_node.findtext("ymin", "nan")),
                xmax=float(box_node.findtext("xmax", "nan")),
                ymax=float(box_node.findtext("ymax", "nan")),
            )
        except ValueError as exc:
            raise AnnotationError(f"Non-numeric box in {xml_path}") from exc
        objects.append(ObjectAnnotation(class_name=class_name, box=box))

    if not objects:
        raise AnnotationError(f"No <object> entries in {xml_path}")

    resolved_image = Path(image_path) if image_path is not None else Path(root.findtext("filename", ""))
    return ImageAnnotation(
        image_path=resolved_image,
        xml_path=xml_path,
        width=width,
        height=height,
        objects=tuple(objects),
    )
