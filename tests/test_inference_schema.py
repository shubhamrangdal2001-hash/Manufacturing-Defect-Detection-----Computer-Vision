from defect_detection.models.predictor import Detection, Prediction


def test_prediction_serialization():
    prediction = Prediction(
        image_name="steel.jpg",
        image_width=200,
        image_height=200,
        detections=[Detection(5, "scratches", 0.9, (10.0, 20.0, 100.0, 120.0))],
        latency_ms={"total": 12.3},
    )
    result = prediction.to_dict()
    assert result["detections"][0]["class_name"] == "scratches"
    assert result["latency_ms"]["total"] == 12.3
