from crop_disease.api import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_api_root_lists_health_and_documentation_routes():
    response = client.get("/")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "online"
    assert payload["health"] == "/health"
    assert payload["documentation"] == "/docs"
    assert "run_four_agents" in payload["endpoints"]


def test_health_reports_dataset_multi_agent_mode():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["mode"] == "automated_dataset_multi_agent"


def test_workflow_status_uses_dataset_images_and_four_agents():
    response = client.get("/workflow/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["image_upload_required"] is False
    assert payload["external_weather_api"] is True
    assert payload["manual_farmer_update_required"] is False
    assert payload["agents"] == ["vision", "reasoning", "treatment", "monitoring"]
    assert payload["bounded_feedback"] is False


def test_old_image_upload_and_weather_alias_routes_are_removed():
    assert client.post("/diagnose").status_code == 404
    assert client.get("/weather/daily").status_code == 404

def test_weather_endpoint_validates_coordinates_and_calls_source(monkeypatch):
    import crop_disease.api as api
    monkeypatch.setattr(api, "fetch_nasa_power_daily", lambda lat, lon, start=None, end=None: {"status":"available","latest_observation_date":"2026-12-07","requested_location":{"latitude":lat,"longitude":lon},"observations":[]})
    response=client.get("/weather/power/daily?latitude=30.7&longitude=76.8")
    assert response.status_code==200
    assert response.json()["requested_location"]["latitude"]==30.7
    assert client.get("/weather/power/daily?latitude=91&longitude=0").status_code==422


def test_dataset_registry_contains_context_knowledge_sources():
    response = client.get("/datasets/registry")
    assert response.status_code == 200
    ids = {item["id"] for item in response.json()["datasets"]}
    assert {"plantvillage", "plantdoc", "eth_wheat_timeseries",
            "ixr_crop_disease_qa", "plant_expert_vqa", "cabi_plantwiseplus", "nasa_power_daily_weather", "imd_winds_weather"} <= ids


def test_dataset_image_endpoint_uses_configured_directory(monkeypatch, tmp_path):
    import crop_disease.api as api

    image = tmp_path / "Tomato" / "leaf.jpg"
    image.parent.mkdir()
    image.write_bytes(b"image")
    monkeypatch.setattr(api, "DEFAULT_IMAGE_DATASET_DIR", tmp_path)
    monkeypatch.setattr(api, "discover_dataset_images", lambda: [image])

    response = client.get("/datasets/images")
    assert response.status_code == 200
    payload = response.json()
    assert payload["directory"] == str(tmp_path)
    assert payload["total_images"] == 1
    assert payload["items"][0]["relative_path"] == "Tomato/leaf.jpg"


def test_workflow_status_reports_configured_image_directory(monkeypatch, tmp_path):
    import crop_disease.api as api

    monkeypatch.setattr(api, "DEFAULT_IMAGE_DATASET_DIR", tmp_path)
    monkeypatch.setattr(api, "discover_dataset_images", lambda: [])
    response = client.get("/workflow/status")
    assert response.status_code == 200
    assert response.json()["dataset_image_directory"] == str(tmp_path)


def test_workflow_run_returns_database_case_history(monkeypatch):
    import crop_disease.api as api

    monkeypatch.setattr(api, "run_dataset_vision_batch", lambda limit, offset=0: {
        "status": "dataset_bootstrap_failed",
        "images_processed": 0,
        "limit": limit,
        "offset": offset,
        "bootstrap_error_detail": "Model artifact is missing.",
        "results": [],
    })
    monkeypatch.setattr(api, "list_cases", lambda limit, offset=0: [
        {"id": "saved-case-1", "crop": "Tomato", "disease": "Late blight", "status": "evidence_insufficient"}
    ])

    response = client.post("/workflow/run?limit=5&offset=10")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "dataset_bootstrap_failed"
    assert payload["offset"] == 10
    assert payload["case_history"][0]["id"] == "saved-case-1"
    assert payload["database_status"] == {"connected": True, "saved_cases_returned": 1}


def test_case_history_supports_pagination(monkeypatch):
    import crop_disease.api as api

    monkeypatch.setattr(api, "list_cases", lambda limit, offset=0: [
        {"id": f"case-{index}", "crop": "Tomato", "disease": "Leaf spot", "status": "saved"}
        for index in range(offset, offset + limit)
    ])
    response = client.get("/cases?limit=2&offset=4")
    assert response.status_code == 200
    payload = response.json()
    assert [item["id"] for item in payload["items"]] == ["case-4", "case-5"]
    assert payload["offset"] == 4
    assert payload["has_more"] is True


def test_farmer_feedback_is_saved_and_worsening_triggers_bounded_recheck(monkeypatch, tmp_path):
    from datetime import date, timedelta
    from crop_disease.services.database import save_case, get_case

    monkeypatch.setenv("CROP_DISEASE_DB_PATH", str(tmp_path / "farmer-feedback.sqlite3"))
    saved = save_case({
        "status": "awaiting_follow_up",
        "diagnosis": {
            "crop": "Grape",
            "disease": "Black rot",
            "interpretation": "Research model prediction only.",
        },
        "evidence": {"status": "disease_specific_evidence_available", "sources": []},
        "observation": {"observation_date": (date.today() - timedelta(days=2)).isoformat()},
    })
    response = client.post(
        f"/cases/{saved['id']}/feedback",
        json={
            "observed_on": (date.today() - timedelta(days=1)).isoformat(),
            "reported_trend": "worsening",
            "notes": "More spots noticed.",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["monitoring"]["status"] == "reassessment_required"
    assert payload["feedback_reassessment"]["treatment_status"] == "treatment_blocked"
    loaded = get_case(saved["id"])
    assert loaded["feedback"][0]["reported_trend"] == "worsening"
    assert loaded["report"]["feedback_reassessment"]["reasoning_status"] in {
        "reasoning_complete", "evidence_insufficient"
    }



def test_workflow_status_counts_new_and_previously_processed_images(monkeypatch, tmp_path):
    import os
    import crop_disease.api as api

    processed_image = tmp_path / "processed.jpg"
    new_image = tmp_path / "new.jpg"
    processed_image.write_bytes(b"image")
    new_image.write_bytes(b"image")
    monkeypatch.setattr(api, "DEFAULT_IMAGE_DATASET_DIR", tmp_path)
    monkeypatch.setattr(api, "inspect_dataset_directory", lambda: {
        "directory": str(tmp_path), "total_files": 2
    })
    monkeypatch.setattr(api, "discover_dataset_images", lambda: [processed_image, new_image])
    monkeypatch.setattr(
        api, "list_processed_dataset_sources",
        lambda: {os.path.normcase(os.path.abspath(str(processed_image)))},
    )

    response = client.get("/workflow/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["dataset_images_available"] == 2
    assert payload["dataset_new_images_available"] == 1
    assert payload["dataset_processed_images"] == 1



def test_farmer_feedback_dates_must_be_later_than_all_previous_updates(monkeypatch, tmp_path):
    from datetime import date, timedelta
    from crop_disease.services.database import save_case

    monkeypatch.setenv("CROP_DISEASE_DB_PATH", str(tmp_path / "feedback-dates.sqlite3"))
    saved = save_case({
        "status": "awaiting_follow_up",
        "diagnosis": {"crop": "Tomato", "disease": "Early blight"},
        "observation": {"observation_date": (date.today() - timedelta(days=5)).isoformat()},
    })
    first_date = date.today() - timedelta(days=2)
    first = client.post(
        f"/cases/{saved['id']}/feedback",
        json={"observed_on": first_date.isoformat(), "reported_trend": "stable"},
    )
    assert first.status_code == 200

    earlier_date = date.today() - timedelta(days=3)
    earlier = client.post(
        f"/cases/{saved['id']}/feedback",
        json={"observed_on": earlier_date.isoformat(), "reported_trend": "improving"},
    )
    assert earlier.status_code == 422
    assert "later than every previous feedback date" in earlier.json()["detail"]


def test_uncertain_farmer_feedback_triggers_recheck_without_authorizing_treatment(monkeypatch, tmp_path):
    from datetime import date, timedelta
    from crop_disease.services.database import save_case, get_case
    import crop_disease.api as api

    monkeypatch.setenv("CROP_DISEASE_DB_PATH", str(tmp_path / "uncertain-feedback.sqlite3"))
    saved = save_case({
        "status": "awaiting_follow_up",
        "diagnosis": {"crop": "Grape", "disease": "Black rot"},
        "observation": {"observation_date": (date.today() - timedelta(days=2)).isoformat()},
    })
    monkeypatch.setattr(api, "reasoning_agent", lambda state: {
        "status": "evidence_insufficient",
        "reasoning_summary": {"summary": "No independently reviewed treatment evidence."},
        "retrieved_evidence": [],
    })
    monkeypatch.setattr(api, "treatment_agent", lambda state: {
        "status": "treatment_blocked",
        "treatment_status": "treatment_blocked",
        "treatment_plan": {
            "status": "treatment_blocked",
            "requires_expert_review": True,
            "reason": "No independently authorized evidence is available.",
            "source_count": 0,
            "chemical_dosages_generated": False,
        },
    })

    response = client.post(
        f"/cases/{saved['id']}/feedback",
        json={
            "observed_on": (date.today() - timedelta(days=1)).isoformat(),
            "reported_trend": "uncertain",
            "notes": "Unable to tell whether symptoms are spreading.",
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["monitoring"]["status"] == "reassessment_required"
    assert payload["feedback_reassessment"]["treatment_status"] == "treatment_blocked"
    loaded = get_case(saved["id"])
    assert loaded["feedback"][0]["reported_trend"] == "uncertain"
    assert loaded["report"]["treatment"]["status"] == "treatment_blocked"
