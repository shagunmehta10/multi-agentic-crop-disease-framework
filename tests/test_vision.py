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
