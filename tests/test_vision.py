from crop_disease.agents.vision import CONFIDENCE_THRESHOLD, _split_class_name, vision_agent


def test_class_name_is_split_into_crop_and_disease():
    assert _split_class_name("Tomato___Early_blight") == ("Tomato", "Early blight")


def test_vision_agent_waits_for_dataset_image():
    result = vision_agent({})
    assert result["status"] == "awaiting_dataset_image"
    assert "diagnosis" not in result
    assert "configured dataset" in result["messages"][0]


def test_vision_agent_does_not_predict_without_model(tmp_path, monkeypatch):
    model = tmp_path / "missing.keras"
    classes = tmp_path / "class_names.json"
    monkeypatch.setenv("CROP_DISEASE_MODEL_PATH", str(model))
    monkeypatch.setenv("CROP_DISEASE_CLASS_NAMES_PATH", str(classes))
    result = vision_agent({"image_path": "leaf.jpg"})
    assert result["status"] == "vision_model_not_configured"
    assert "diagnosis" not in result


def test_confidence_threshold_is_explicit():
    assert 0.5 < CONFIDENCE_THRESHOLD < 1.0


def test_vision_agent_rejects_crop_label_mismatch(tmp_path, monkeypatch):
    model = tmp_path / "model.keras"
    classes = tmp_path / "class_names.json"
    model.write_bytes(b"placeholder")
    classes.write_text('["Tomato___Early_blight"]', encoding="utf-8")
    monkeypatch.setenv("CROP_DISEASE_MODEL_PATH", str(model))
    monkeypatch.setenv("CROP_DISEASE_CLASS_NAMES_PATH", str(classes))
    monkeypatch.setattr(
        "crop_disease.agents.vision._predict",
        lambda *_args: ("Tomato___Early_blight", 0.91),
    )
    result = vision_agent({"image_path": "leaf.jpg", "crop_name": "Potato"})
    assert result["status"] == "crop_mismatch_review"
    assert "diagnosis" not in result


def test_vision_agent_records_softmax_score_limitation(tmp_path, monkeypatch):
    model = tmp_path / "model.keras"
    classes = tmp_path / "class_names.json"
    model.write_bytes(b"placeholder")
    classes.write_text('["Tomato___Early_blight"]', encoding="utf-8")
    monkeypatch.setenv("CROP_DISEASE_MODEL_PATH", str(model))
    monkeypatch.setenv("CROP_DISEASE_CLASS_NAMES_PATH", str(classes))
    monkeypatch.setattr(
        "crop_disease.agents.vision._predict",
        lambda *_args: ("Tomato___Early_blight", 0.91),
    )
    result = vision_agent({"image_path": "leaf.jpg", "crop_name": "Tomato"})
    assert result["status"] == "diagnosis_generated"
    assert result["diagnosis"]["score_interpretation"] == (
        "uncalibrated_softmax_score_not_a_clinical_or_field_probability"
    )


def test_onnx_preprocessing_matches_mobilenet_v2_range():
    import numpy as np
    from crop_disease.agents.vision import _preprocess_onnx_image

    pixels = np.array([[[0.0, 127.5, 255.0]]], dtype=np.float32)
    prepared = _preprocess_onnx_image(pixels)
    assert np.allclose(prepared, [[[-1.0, 0.0, 1.0]]])


def test_vision_agent_accepts_onnx_model_configuration(tmp_path, monkeypatch):
    onnx_model = tmp_path / "model.onnx"
    classes = tmp_path / "class_names.json"
    onnx_model.write_bytes(b"placeholder")
    classes.write_text('["Tomato___Early_blight"]', encoding="utf-8")
    monkeypatch.setenv("CROP_DISEASE_ONNX_MODEL_PATH", str(onnx_model))
    monkeypatch.setenv("CROP_DISEASE_MODEL_PATH", str(tmp_path / "missing.keras"))
    monkeypatch.setenv("CROP_DISEASE_CLASS_NAMES_PATH", str(classes))
    monkeypatch.setattr(
        "crop_disease.agents.vision._predict",
        lambda *_args: ("Tomato___Early_blight", 0.91),
    )
    result = vision_agent({"image_path": "leaf.jpg", "crop_name": "Tomato"})
    assert result["status"] == "diagnosis_generated"
    assert result["diagnosis"]["disease"] == "Early blight"


def test_experimental_severity_estimate_is_separate_from_model_confidence(tmp_path):
    from PIL import Image
    from crop_disease.agents.vision import _estimate_experimental_severity

    image = Image.new("RGB", (100, 100), (35, 130, 45))
    pixels = image.load()
    for x in range(50):
        for y in range(100):
            pixels[x, y] = (125, 75, 35)
    path = tmp_path / "leaf.png"
    image.save(path)
    result = _estimate_experimental_severity(str(path))
    assert result["level"] == "high"
    assert result["affected_area_percent"] is not None
    assert result["method"] == "experimental_hsv_color_heuristic"
    assert result["validated"] is False


def test_experimental_severity_returns_unknown_for_unusable_image(tmp_path):
    from PIL import Image
    from crop_disease.agents.vision import _estimate_experimental_severity

    path = tmp_path / "blank.png"
    Image.new("RGB", (32, 32), "white").save(path)
    result = _estimate_experimental_severity(str(path))
    assert result["level"] == "unknown"
    assert result["affected_area_percent"] is None
