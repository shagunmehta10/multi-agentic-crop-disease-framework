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
    assert "run_three_agents" in payload["endpoints"]


def test_health_reports_dataset_multi_agent_mode():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["mode"] == "automated_dataset_multi_agent"


def test_workflow_status_uses_dataset_images_and_three_agents():
    response = client.get("/workflow/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["image_upload_required"] is False
    assert payload["external_weather_api"] is False
    assert payload["weather_provider"] is None
    assert payload["data_context_mode"] == "approved_local_datasets_only"
    assert payload["manual_farmer_update_required"] is False
    assert payload["agents"] == ["vision", "reasoning", "treatment"]
    assert payload["monitoring_mode"] == "deferred"
    assert payload["monitoring_deferred"] is True
    assert "workflow_ready" in payload
    assert "workflow_blockers" in payload
    assert payload["model_artifacts"]["verification_scope"].startswith("non_empty_files")


def test_old_image_upload_and_weather_alias_routes_are_removed():
    assert client.post("/diagnose").status_code == 404
    assert client.get("/weather/daily").status_code == 404

def test_nasa_power_weather_endpoint_is_removed():
    assert client.get("/weather/power/daily?latitude=30.7&longitude=76.8").status_code == 404
    assert client.get("/weather/daily").status_code == 404


def test_dataset_registry_contains_context_knowledge_sources():
    response = client.get("/datasets/registry")
    assert response.status_code == 200
    ids = {item["id"] for item in response.json()["datasets"]}
    assert ids == {"plantvillage", "icar_guidance", "cabi_plantwiseplus"}
    assert "nasa_power_daily_weather" not in ids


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
    assert payload["database_status"]["connected"] is True
    assert payload["database_status"]["backend"] in {"sqlite", "postgresql"}
    assert payload["database_status"]["durable_across_service_restarts"] is (
        payload["database_status"]["backend"] == "postgresql"
    )
    assert payload["database_status"]["saved_cases_returned"] == 1


def test_case_history_supports_pagination(monkeypatch):
    import crop_disease.api as api

    monkeypatch.setattr(api, "list_cases", lambda limit, offset=0: [
        {"id": f"case-{index}", "crop": "Tomato", "disease": "Leaf spot", "status": "saved"}
        for index in range(offset, offset + limit)
    ])
    monkeypatch.setattr(api, "count_cases", lambda: 3)
    response = client.get("/cases?limit=2&offset=4")
    assert response.status_code == 200
    payload = response.json()
    assert [item["id"] for item in payload["items"]] == ["case-4", "case-5"]
    assert payload["offset"] == 4
    assert payload["has_more"] is True
    assert payload["total"] == 3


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



def test_manual_farmer_updates_are_disabled_until_monitoring_phase():
    response = client.post(
        "/cases/not-a-real-case/feedback",
        json={"observed_on": "2026-12-10", "reported_trend": "stable"},
    )
    assert response.status_code == 410
    assert "monitoring is deferred" in response.json()["detail"].lower()



def test_workflow_run_does_not_claim_database_connected_when_check_fails(monkeypatch):
    import crop_disease.api as api

    monkeypatch.setattr(api, "run_dataset_vision_batch", lambda limit, offset=0: {
        "status": "completed", "images_processed": 0, "limit": limit,
        "offset": offset, "results": [],
    })
    monkeypatch.setattr(api, "database_is_connected", lambda: False)

    response = client.post("/workflow/run?limit=1")
    assert response.status_code == 200
    payload = response.json()
    assert payload["database_status"]["connected"] is False
    assert payload["database_status"]["backend"] in {"sqlite", "postgresql"}
    assert payload["database_status"]["durable_across_service_restarts"] is (
        payload["database_status"]["backend"] == "postgresql"
    )
    assert payload["database_status"]["saved_cases_returned"] == 0
    assert payload["case_history"] == []



def test_workflow_status_remains_available_when_database_is_unavailable(monkeypatch):
    import crop_disease.api as api

    monkeypatch.setattr(api, "database_is_connected", lambda: False)
    monkeypatch.setattr(
        api, "list_processed_dataset_sources",
        lambda: (_ for _ in ()).throw(AssertionError("database history must not be queried")),
    )
    monkeypatch.setattr(api, "discover_dataset_images", lambda: [])

    response = client.get("/workflow/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["database_status"]["connected"] is False
    assert payload["dataset_processed_images"] is None
    assert payload["dataset_new_images_available"] is None
    assert payload["dataset_image_status"] in {
        "pending_bootstrap", "blocked_model_artifacts"
    }


def test_workflow_status_reports_model_artifact_readiness(monkeypatch, tmp_path):
    import crop_disease.api as api

    onnx_path = tmp_path / "model.onnx"
    class_path = tmp_path / "class_names.json"
    onnx_path.write_bytes(b"onnx")
    class_path.write_text('["Tomato___Early_blight"]', encoding="utf-8")
    monkeypatch.setattr(api, "_model_paths", lambda: (tmp_path / "model.keras", class_path))
    monkeypatch.setattr(api, "_onnx_model_path", lambda: onnx_path)
    monkeypatch.setattr(api, "discover_dataset_images", lambda: [])

    response = client.get("/workflow/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["model_artifacts"]["ready"] is True
    assert payload["model_artifacts"]["runtime"] == "onnx"
    assert payload["model_artifacts"]["class_names_available"] is True



def test_workflow_status_distinguishes_empty_tabular_catalogue_from_image_dataset(monkeypatch, tmp_path):
    import crop_disease.api as api

    monkeypatch.setattr(api, "inspect_dataset_directory", lambda: {
        "directory": str(tmp_path), "available": True, "total_files": 0, "datasets": []
    })
    monkeypatch.setattr(api, "discover_dataset_images", lambda: [])
    monkeypatch.setattr(api, "database_is_connected", lambda: False)
    monkeypatch.setattr(api, "_model_paths", lambda: (tmp_path / "model.keras", tmp_path / "classes.json"))
    monkeypatch.setattr(api, "_onnx_model_path", lambda: tmp_path / "model.onnx")

    response = client.get("/workflow/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["dataset_files"] == 0
    assert payload["dataset_catalog_status"] == "empty"
    assert payload["dataset_image_status"] == "blocked_model_artifacts"
    assert payload["dataset_image_bootstrap"] == "blocked_missing_model_artifacts"
    assert payload["external_weather_api"] is False
    assert payload["weather_provider"] is None


def test_workflow_status_marks_image_bootstrap_when_model_artifacts_exist(monkeypatch, tmp_path):
    import crop_disease.api as api

    model = tmp_path / "model.onnx"
    classes = tmp_path / "class_names.json"
    model.write_bytes(b"model")
    classes.write_text('["Tomato___Early_blight"]', encoding="utf-8")
    monkeypatch.setattr(api, "database_is_connected", lambda: False)
    monkeypatch.setattr(api, "discover_dataset_images", lambda: [])
    monkeypatch.setattr(api, "_model_paths", lambda: (tmp_path / "model.keras", classes))
    monkeypatch.setattr(api, "_onnx_model_path", lambda: model)

    response = client.get("/workflow/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["dataset_image_status"] == "pending_bootstrap"
    assert payload["dataset_image_bootstrap"] == "automatic_on_workflow_run"



def test_workflow_status_rejects_empty_model_and_invalid_class_mapping(monkeypatch, tmp_path):
    import crop_disease.api as api

    model = tmp_path / "model.onnx"
    classes = tmp_path / "class_names.json"
    model.write_bytes(b"")
    classes.write_text('{"not": "a class list"}', encoding="utf-8")
    monkeypatch.setattr(api, "database_is_connected", lambda: False)
    monkeypatch.setattr(api, "discover_dataset_images", lambda: [])
    monkeypatch.setattr(api, "_model_paths", lambda: (tmp_path / "model.keras", classes))
    monkeypatch.setattr(api, "_onnx_model_path", lambda: model)

    response = client.get("/workflow/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["model_artifacts"]["ready"] is False
    assert payload["model_artifacts"]["runtime"] is None
    assert payload["model_artifacts"]["class_names_available"] is False
    assert payload["model_artifacts"]["class_count"] == 0


def test_workflow_status_does_not_call_images_ready_without_model(monkeypatch, tmp_path):
    import crop_disease.api as api

    image = tmp_path / "Tomato___Early_blight" / "leaf.jpg"
    image.parent.mkdir()
    image.write_bytes(b"image")
    monkeypatch.setattr(api, "database_is_connected", lambda: False)
    monkeypatch.setattr(api, "discover_dataset_images", lambda: [image])
    monkeypatch.setattr(api, "_model_paths", lambda: (tmp_path / "missing.keras", tmp_path / "missing.json"))
    monkeypatch.setattr(api, "_onnx_model_path", lambda: tmp_path / "missing.onnx")

    response = client.get("/workflow/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["dataset_images_available"] == 1
    assert payload["dataset_image_status"] == "blocked_model_artifacts"
    assert payload["dataset_image_bootstrap"] == "available"
    assert payload["workflow_ready"] is False
    assert any("Model files" in item for item in payload["workflow_blockers"])


def test_cors_allows_only_the_agromind_dashboard_origin():
    allowed = client.options(
        "/health",
        headers={
            "Origin": "https://agromultiagent.vercel.app",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "accept",
        },
    )
    assert allowed.headers.get("access-control-allow-origin") == "https://agromultiagent.vercel.app"

    denied = client.options(
        "/health",
        headers={
            "Origin": "https://unrelated-project.vercel.app",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "accept",
        },
    )
    assert "access-control-allow-origin" not in denied.headers



def test_case_image_serves_only_a_saved_approved_dataset_image(monkeypatch, tmp_path):
    import crop_disease.api as api

    image = tmp_path / "Tomato___Early_blight" / "leaf.jpg"
    image.parent.mkdir()
    image.write_bytes(b"\xff\xd8\xffsample")
    monkeypatch.setattr(api, "DEFAULT_IMAGE_DATASET_DIR", tmp_path)
    monkeypatch.setattr(api, "discover_dataset_images", lambda: [image])
    monkeypatch.setattr(api, "get_case", lambda case_id: {
        "id": case_id,
        "report": {"context": {"dataset_source": str(image)}},
    })
    monkeypatch.setattr(api, "get_case_image", lambda case_id: None)

    response = client.get("/cases/sample-case/image")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/jpeg")
    assert response.content == b"\xff\xd8\xffsample"


def test_case_image_rejects_paths_outside_approved_dataset(monkeypatch, tmp_path):
    import crop_disease.api as api

    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"not-approved")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    monkeypatch.setattr(api, "DEFAULT_IMAGE_DATASET_DIR", dataset)
    monkeypatch.setattr(api, "discover_dataset_images", lambda: [])
    monkeypatch.setattr(api, "get_case", lambda case_id: {
        "id": case_id,
        "report": {"context": {"dataset_source": str(outside)}},
    })
    monkeypatch.setattr(api, "get_case_image", lambda case_id: None)

    response = client.get("/cases/sample-case/image")
    assert response.status_code == 404


def test_case_image_returns_not_found_when_report_has_no_image(monkeypatch):
    import crop_disease.api as api

    monkeypatch.setattr(api, "get_case", lambda case_id: {
        "id": case_id, "report": {"context": {}}
    })
    monkeypatch.setattr(api, "get_case_image", lambda case_id: None)
    response = client.get("/cases/sample-case/image")
    assert response.status_code == 404
