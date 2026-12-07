from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from crop_disease.api import app, _validate_image_bytes

client = TestClient(app)


def _png_bytes():
    image = Image.new("RGB", (32, 32), color=(30, 150, 40))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_diagnose_rejects_non_image_upload():
    response = client.post(
        "/diagnose",
        files={"image": ("leaf.png", b"not-an-image", "image/png")},
    )
    assert response.status_code == 400


def test_diagnose_accepts_image_and_returns_safe_model_status(monkeypatch, tmp_path):
    monkeypatch.setenv("CROP_DISEASE_MODEL_PATH", str(tmp_path / "missing.keras"))
    monkeypatch.setenv("CROP_DISEASE_CLASS_NAMES_PATH", str(tmp_path / "missing.json"))
    response = client.post(
        "/diagnose",
        files={"image": ("leaf.png", _png_bytes(), "image/png")},
        data={"crop_name": "Tomato", "growth_stage": "flowering"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "vision_model_not_configured"
    assert "diagnosis" not in payload


def test_diagnose_rejects_unsupported_file_type():
    response = client.post(
        "/diagnose",
        files={"image": ("leaf.gif", b"GIF89a", "image/gif")},
    )
    assert response.status_code == 415

def test_diagnose_requires_coordinate_pair():
    response = client.post(
        "/diagnose",
        files={"image": ("leaf.png", _png_bytes(), "image/png")},
        data={"latitude": "28.5"},
    )
    assert response.status_code == 422


def test_diagnose_rejects_out_of_range_coordinates():
    response = client.post(
        "/diagnose",
        files={"image": ("leaf.png", _png_bytes(), "image/png")},
        data={"latitude": "95", "longitude": "77"},
    )
    assert response.status_code == 422


def test_diagnose_rejects_file_over_limit(monkeypatch):
    import crop_disease.api as api_module

    monkeypatch.setattr(api_module, "MAX_IMAGE_BYTES", 16)
    response = client.post(
        "/diagnose",
        files={"image": ("leaf.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 413


def test_workflow_demo_returns_structured_case_report():
    response = client.post("/workflow/demo")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "awaiting_image"
    assert payload["case_report"]["schema_version"] == "1.0"
    assert payload["case_report"]["diagnosis"] is None
    assert payload["case_report"]["limitations"]


def test_diagnose_rejects_extension_that_disagrees_with_image_bytes():
    response = client.post(
        "/diagnose",
        files={"image": ("leaf.jpg", _png_bytes(), "image/jpeg")},
    )
    assert response.status_code == 415


def test_diagnose_rejects_mime_type_that_disagrees_with_extension():
    response = client.post(
        "/diagnose",
        files={"image": ("leaf.png", _png_bytes(), "image/jpeg")},
    )
    assert response.status_code == 415


def test_diagnose_rejects_image_exceeding_pixel_limit(monkeypatch):
    import crop_disease.api as api_module

    monkeypatch.setattr(api_module, "MAX_IMAGE_PIXELS", 100)
    response = client.post(
        "/diagnose",
        files={"image": ("leaf.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 413


def test_monitor_rejects_image_with_invalid_declared_format():
    response = client.post(
        "/monitor/compare-aligned-masks",
        files={
            "baseline_image": ("baseline.jpg", _png_bytes(), "image/jpeg"),
            "follow_up_image": ("followup.png", _png_bytes(), "image/png"),
            "baseline_mask": ("baseline-mask.png", _png_bytes(), "image/png"),
            "follow_up_mask": ("followup-mask.png", _png_bytes(), "image/png"),
        },
        data={
            "baseline_date": "2026-01-01",
            "follow_up_date": "2026-01-02",
            "sequence_id": "wheat-001",
            "alignment_confirmed": "true",
        },
    )
    assert response.status_code == 415


def test_monitor_rejects_mime_extension_mismatch_for_any_upload():
    response = client.post(
        "/monitor/compare-aligned-masks",
        files={
            "baseline_image": ("baseline.png", _png_bytes(), "image/png"),
            "follow_up_image": ("followup.png", _png_bytes(), "image/png"),
            "baseline_mask": ("mask.jpg", _png_bytes(), "image/jpeg"),
            "follow_up_mask": ("followup-mask.png", _png_bytes(), "image/png"),
        },
        data={
            "baseline_date": "2026-01-01",
            "follow_up_date": "2026-01-02",
            "sequence_id": "wheat-001",
            "alignment_confirmed": "true",
        },
    )
    assert response.status_code == 415


def test_image_validator_returns_dimensions_for_valid_image():
    assert _validate_image_bytes(_png_bytes(), "leaf.png", "image/png") == (32, 32)


def test_image_validator_rejects_mime_and_extension_disagreement():
    from fastapi import HTTPException
    import pytest

    with pytest.raises(HTTPException) as error:
        _validate_image_bytes(_png_bytes(), "leaf.png", "image/jpeg")
    assert error.value.status_code == 415


def test_image_validator_rejects_corrupt_bytes():
    from fastapi import HTTPException
    import pytest

    with pytest.raises(HTTPException) as error:
        _validate_image_bytes(b"not an image", "leaf.png", "image/png")
    assert error.value.status_code == 400


def test_dashboard_is_served_by_fastapi():
    response = client.get("/")
    assert response.status_code == 200
    assert "AgroMind" in response.text
    assert 'href="/assets/styles.css"' in response.text


def test_dashboard_assets_are_served():
    css = client.get("/assets/styles.css")
    js = client.get("/assets/app.js")
    assert css.status_code == 200
    assert "background" in css.text
    assert js.status_code == 200
    assert '"/diagnose"' in js.text or "'/diagnose'" in js.text


def test_diagnose_captures_timestamp_and_gps_metadata(monkeypatch, tmp_path):
    monkeypatch.setenv("CROP_DISEASE_MODEL_PATH", str(tmp_path / "missing.keras"))
    monkeypatch.setenv("CROP_DISEASE_CLASS_NAMES_PATH", str(tmp_path / "missing.json"))
    response = client.post(
        "/diagnose",
        files={"image": ("leaf.png", _png_bytes(), "image/png")},
        data={
            "observed_at": "2026-12-07T17:30:00+05:30",
            "timezone": "Asia/Kolkata",
            "observation_date": "2026-12-07",
            "latitude": "28.25",
            "longitude": "77.07",
            "altitude": "215.5",
            "location_accuracy_m": "12.0",
        },
    )
    assert response.status_code == 200
    report = response.json()["case_report"]
    assert report["observation"]["observed_at"] == "2026-12-07T17:30:00+05:30"
    assert report["observation"]["timezone"] == "Asia/Kolkata"
    assert report["observation"]["latitude"] == 28.25
    assert report["observation"]["longitude"] == 77.07
    assert report["observation"]["altitude_m"] == 215.5
    assert report["monitoring_plan"]["window_days"] == 7
    assert [item["day"] for item in report["monitoring_plan"]["checkpoints"]] == [3, 7]


def test_diagnose_uses_server_timestamp_when_client_timestamp_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("CROP_DISEASE_MODEL_PATH", str(tmp_path / "missing.keras"))
    monkeypatch.setenv("CROP_DISEASE_CLASS_NAMES_PATH", str(tmp_path / "missing.json"))
    response = client.post(
        "/diagnose",
        files={"image": ("leaf.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    observation = response.json()["case_report"]["observation"]
    assert observation["observed_at"]
    assert observation["observation_date"]


def test_case_follow_up_requires_retention_consent(monkeypatch, tmp_path):
    monkeypatch.setenv("CROP_DISEASE_DB_PATH", str(tmp_path / "cases.sqlite3"))
    monkeypatch.setenv("CROP_DISEASE_MODEL_PATH", str(tmp_path / "missing.keras"))
    monkeypatch.setenv("CROP_DISEASE_CLASS_NAMES_PATH", str(tmp_path / "missing.json"))
    first = client.post(
        "/diagnose",
        files={"image": ("leaf.png", _png_bytes(), "image/png")},
        data={"retain_images": "true"},
    )
    assert first.status_code == 200
    case_id = first.json()["case_id"]
    denied = client.post(
        f"/cases/{case_id}/follow-up",
        files={"image": ("follow-up.png", _png_bytes(), "image/png")},
        data={"retain_images": "false"},
    )
    assert denied.status_code == 400


def test_case_follow_up_saves_private_linked_image(monkeypatch, tmp_path):
    monkeypatch.setenv("CROP_DISEASE_DB_PATH", str(tmp_path / "cases.sqlite3"))
    monkeypatch.setenv("CROP_DISEASE_MODEL_PATH", str(tmp_path / "missing.keras"))
    monkeypatch.setenv("CROP_DISEASE_CLASS_NAMES_PATH", str(tmp_path / "missing.json"))
    first = client.post(
        "/diagnose",
        files={"image": ("leaf.png", _png_bytes(), "image/png")},
        data={
            "retain_images": "true",
            "observed_at": "2026-12-07T10:00:00+05:30",
            "timezone": "Asia/Kolkata",
        },
    )
    assert first.status_code == 200
    payload = first.json()
    assert payload["image_retention_enabled"] is True
    assert payload["baseline_observation_id"]
    case_id = payload["case_id"]
    follow = client.post(
        f"/cases/{case_id}/follow-up",
        files={"image": ("follow-up.png", _png_bytes(), "image/png")},
        data={
            "retain_images": "true",
            "observed_at": "2026-12-10T10:00:00+05:30",
            "timezone": "Asia/Kolkata",
        },
    )
    assert follow.status_code == 200
    assert follow.json()["comparison"]["status"] == "stored_pending_visual_review"
    observations = client.get(f"/cases/{case_id}/observations")
    assert observations.status_code == 200
    assert [item["observation_type"] for item in observations.json()["items"]] == ["baseline", "follow_up"]
