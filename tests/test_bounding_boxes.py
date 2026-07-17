from defect_detection.vision.bounding_boxes import (
    BoxXYXY,
    intersection_over_union,
    voc_to_yolo,
    yolo_to_voc,
)


def test_voc_yolo_round_trip():
    original = BoxXYXY(20, 40, 120, 140)
    yolo = voc_to_yolo(original, image_width=200, image_height=200)
    restored = yolo_to_voc(*yolo, image_width=200, image_height=200)
    assert restored == original


def test_iou_identical_boxes_is_one():
    box = BoxXYXY(10, 10, 50, 50)
    assert intersection_over_union(box, box) == 1.0
