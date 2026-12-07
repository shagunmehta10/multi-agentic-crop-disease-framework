from crop_disease.services.database import get_case, list_cases, save_case


def test_case_is_saved_and_retrievable(monkeypatch, tmp_path):
    monkeypatch.setenv("CROP_DISEASE_DB_PATH", str(tmp_path / "cases.sqlite3"))
    report = {
        "status": "evidence_insufficient",
        "diagnosis": {"crop": "Tomato", "disease": "Early blight"},
        "messages": ["Expert review required."],
    }
    saved = save_case(report, location="Haryana")
    assert saved["crop"] == "Tomato"
    assert saved["disease"] == "Early blight"
    assert get_case(saved["id"])["report"] == report
    assert list_cases()[0]["id"] == saved["id"]


def test_case_history_is_empty_before_first_case(monkeypatch, tmp_path):
    monkeypatch.setenv("CROP_DISEASE_DB_PATH", str(tmp_path / "empty.sqlite3"))
    assert list_cases() == []
    assert get_case("missing") is None


def test_case_observations_store_private_image_bytes(monkeypatch, tmp_path):
    from datetime import datetime, timezone
    from crop_disease.services.database import save_case_observation, list_case_observations, get_observation_image

    monkeypatch.setenv("CROP_DISEASE_DB_PATH", str(tmp_path / "observations.sqlite3"))
    saved = save_case({"status": "saved", "diagnosis": {"crop": "Strawberry", "disease": "Leaf scorch"}})
    image = b"private-test-image"
    observation = save_case_observation(
        saved["id"], image_bytes=image, image_quality={"width": 10},
        observation_type="baseline", observed_at=datetime.now(timezone.utc),
        timezone_name="Asia/Kolkata",
    )
    assert list_case_observations(saved["id"])[0]["id"] == observation["id"]
    assert get_observation_image(saved["id"], observation["id"]) == (image, "baseline")
