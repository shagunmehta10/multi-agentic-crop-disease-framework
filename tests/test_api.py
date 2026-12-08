from crop_disease.api import app
from fastapi.testclient import TestClient

client = TestClient(app)


def test_health_reports_automated_dataset_mode():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["mode"] == "automated_dataset_analysis"


def test_workflow_status_has_no_image_upload_or_external_weather():
    response = client.get("/workflow/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["image_upload_required"] is False
    assert payload["external_weather_api"] is False


def test_old_image_upload_route_is_not_available():
    response = client.post("/diagnose")
    assert response.status_code == 404


def test_old_nasa_weather_route_is_not_available():
    response = client.get("/weather/daily")
    assert response.status_code == 404


def test_dataset_catalog_returns_directory_metadata(tmp_path, monkeypatch):
    import crop_disease.api as api_module
    from crop_disease.services import dataset_catalog

    monkeypatch.setattr(dataset_catalog, "DEFAULT_DATASET_DIR", tmp_path)
    response = client.get("/datasets")
    assert response.status_code == 200
    assert response.json()["available"] is True
    assert response.json()["total_files"] == 0


def test_dataset_analysis_handles_empty_directory(tmp_path, monkeypatch):
    from crop_disease.services import dataset_catalog

    monkeypatch.setattr(dataset_catalog, "DEFAULT_DATASET_DIR", tmp_path)
    response = client.post("/datasets/analyse")
    assert response.status_code == 200
    assert response.json()["status"] == "no_usable_datasets"
    assert response.json()["usable_datasets"] == 0


def test_dataset_registry_endpoint_returns_registered_sources():
    response = client.get("/datasets/registry")
    assert response.status_code == 200
    payload = response.json()
    ids = {item["id"] for item in payload["datasets"]}
    assert {"plantvillage", "plantdoc", "eth_wheat_timeseries", "zenodo_soil_weather_disease"} <= ids
