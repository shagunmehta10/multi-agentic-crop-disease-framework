from fastapi.testclient import TestClient

from crop_disease.api import app

client = TestClient(app)


def test_legacy_follow_up_upload_endpoint_is_removed():
    response = client.post("/monitor/follow-up")
    assert response.status_code == 404


def test_legacy_mask_upload_endpoint_is_removed():
    response = client.post("/monitor/compare-aligned-masks")
    assert response.status_code == 404
