from fastapi.testclient import TestClient

from crop_disease.api import app

client = TestClient(app)


def test_follow_up_endpoint_records_worsening_as_reassessment():
    response = client.post("/monitor/follow-up", json={
        "observation_date": "2026-12-01",
        "follow_up_date": "2026-12-05",
        "reported_trend": "worsening",
        "notes": "More spots reported by farmer",
    })
    assert response.status_code == 200
    assert response.json()["status"] == "reassessment_required"


def test_follow_up_endpoint_rejects_invalid_trend():
    response = client.post("/monitor/follow-up", json={
        "observation_date": "2026-12-01",
        "follow_up_date": "2026-12-05",
        "reported_trend": "much worse",
    })
    assert response.status_code == 422


def test_follow_up_endpoint_rejects_non_later_date():
    response = client.post("/monitor/follow-up", json={
        "observation_date": "2026-12-05",
        "follow_up_date": "2026-12-05",
        "reported_trend": "stable",
    })
    assert response.status_code == 422
