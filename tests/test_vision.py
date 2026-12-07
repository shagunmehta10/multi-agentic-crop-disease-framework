from crop_disease.agents.vision import CONFIDENCE_THRESHOLD, _split_class_name, vision_agent


def test_class_name_is_split_into_crop_and_disease():
    assert _split_class_name("Tomato___Early_blight") == ("Tomato", "Early blight")


def test_vision_agent_waits_for_image():
    result = vision_agent({})
    assert result["status"] == "awaiting_image"
    assert "diagnosis" not in result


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
