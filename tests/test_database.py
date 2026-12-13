from crop_disease.services.database import count_cases, get_case, list_cases, save_case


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


def test_farmer_feedback_is_saved_and_returned_with_its_case(monkeypatch, tmp_path):
    from crop_disease.services.database import save_case_feedback, list_case_feedback, update_case_report

    monkeypatch.setenv("CROP_DISEASE_DB_PATH", str(tmp_path / "feedback.sqlite3"))
    saved = save_case({
        "status": "awaiting_follow_up",
        "diagnosis": {"crop": "Grape", "disease": "Black rot"},
    })
    entry = save_case_feedback(
        saved["id"], observed_on="2026-12-09",
        reported_trend="worsening", notes="More spots noticed on leaves",
    )
    assert entry["source"] == "farmer_reported"
    assert list_case_feedback(saved["id"])[0]["reported_trend"] == "worsening"
    updated_report = {"diagnosis": {"crop": "Grape", "disease": "Black rot"}, "feedback_history": [entry]}
    update_case_report(saved["id"], updated_report, "reassessment_required")
    loaded = get_case(saved["id"])
    assert loaded["status"] == "reassessment_required"
    assert loaded["report"] == updated_report
    assert loaded["feedback"][0]["id"] == entry["id"]



def test_processed_dataset_sources_are_detected_from_saved_reports(monkeypatch, tmp_path):
    import os
    from crop_disease.services.database import list_processed_dataset_sources

    monkeypatch.setenv("CROP_DISEASE_DB_PATH", str(tmp_path / "dataset-sources.sqlite3"))
    image_path = tmp_path / "images" / "Tomato" / "leaf.jpg"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"dataset-image")
    save_case({
        "status": "saved",
        "diagnosis": {"crop": "Tomato", "disease": "Early blight"},
        "context": {"dataset_source": str(image_path)},
    })
    assert os.path.normcase(os.path.abspath(str(image_path))) in list_processed_dataset_sources()


def test_failed_dataset_attempt_is_not_marked_as_processed(monkeypatch, tmp_path):
    import os
    from crop_disease.services.database import list_processed_dataset_sources

    monkeypatch.setenv("CROP_DISEASE_DB_PATH", str(tmp_path / "failed-dataset.sqlite3"))
    image_path = tmp_path / "images" / "Tomato" / "leaf.jpg"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"dataset-image")
    save_case({
        "status": "vision_model_not_configured",
        "diagnosis": None,
        "context": {"dataset_source": str(image_path)},
    })
    assert os.path.normcase(os.path.abspath(str(image_path))) not in list_processed_dataset_sources()


def test_count_cases_is_independent_of_page_size(monkeypatch, tmp_path):
    monkeypatch.setenv("CROP_DISEASE_DB_PATH", str(tmp_path / "count.sqlite3"))
    for index in range(5):
        save_case({"status": "saved", "diagnosis": {"crop": "Tomato", "disease": f"Disease {index}"}})
    assert len(list_cases(limit=2, offset=0)) == 2
    assert count_cases() == 5


def test_case_report_image_bytes_are_persisted_and_retrievable(monkeypatch, tmp_path):
    from crop_disease.services.database import get_case_image

    monkeypatch.setenv("CROP_DISEASE_DB_PATH", str(tmp_path / "case-images.sqlite3"))
    image = b"\\xff\\xd8\\xffdurable-report-image"
    report = {
        "status": "saved",
        "diagnosis": {"crop": "Tomato", "disease": "Early blight"},
        "context": {"dataset_source": "Tomato___Early_blight/pv_test_1.jpg"},
    }

    saved = save_case(report, image_bytes=image)

    assert get_case(saved["id"])["report"] == report
    assert get_case_image(saved["id"]) == (image, "image/jpeg")
