import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from defect_detection.data.loader import pair_images_and_xml, parse_voc_xml
from defect_detection.data.validator import validate_dataset


def _write_voc_xml(path: Path, image_name: str) -> None:
    annotation = ET.Element("annotation")
    ET.SubElement(annotation, "filename").text = image_name
    size = ET.SubElement(annotation, "size")
    ET.SubElement(size, "width").text = "200"
    ET.SubElement(size, "height").text = "200"
    obj = ET.SubElement(annotation, "object")
    ET.SubElement(obj, "name").text = "scratches"
    box = ET.SubElement(obj, "bndbox")
    for key, value in {"xmin": 20, "ymin": 30, "xmax": 150, "ymax": 160}.items():
        ET.SubElement(box, key).text = str(value)
    ET.ElementTree(annotation).write(path, encoding="utf-8")


def test_discovery_parsing_and_validation(tmp_path):
    # Tiny test fixture; never used as training data.
    image_path = tmp_path / "sample.jpg"
    xml_path = tmp_path / "sample.xml"
    cv2.imwrite(str(image_path), np.zeros((200, 200, 3), dtype=np.uint8))
    _write_voc_xml(xml_path, image_path.name)

    pairs, missing_xml, missing_images = pair_images_and_xml(tmp_path)
    assert pairs == [(image_path, xml_path)]
    assert not missing_xml
    assert not missing_images

    parsed = parse_voc_xml(xml_path, image_path)
    assert parsed.objects[0].class_name == "scratches"
    summary = validate_dataset(tmp_path)
    assert summary.valid_pairs == 1
    assert summary.class_counts == {"scratches": 1}
