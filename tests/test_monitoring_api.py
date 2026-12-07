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

def _png_bytes(color=(20, 100, 20), size=(20, 20)):
    from io import BytesIO
    from PIL import Image

    output = BytesIO()
    Image.new("RGB", size, color).save(output, format="PNG")
    return output.getvalue()


def _mask_bytes(foreground_pixels=20, size=(20, 20)):
    from io import BytesIO
    from PIL import Image

    image = Image.new("L", size, 0)
    pixels = image.load()
    for index in range(foreground_pixels):
        pixels[index % size[0], index // size[0]] = 255
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_aligned_mask_comparison_endpoint_reports_measurements_only():
    response = client.post(
        "/monitor/compare-aligned-masks",
        files={
            "baseline_image": ("base.png", _png_bytes(), "image/png"),
            "follow_up_image": ("follow.png", _png_bytes(), "image/png"),
            "baseline_mask": ("base-mask.png", _mask_bytes(20), "image/png"),
            "follow_up_mask": ("follow-mask.png", _mask_bytes(40), "image/png"),
        },
        data={
            "baseline_date": "2026-12-01",
            "follow_up_date": "2026-12-05",
            "sequence_id": "wheat-001",
            "alignment_confirmed": "true",
        },
    )
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "measurement_only_expert_interpretation_required"
    assert result["mask_measurements"]["change_percentage_points"] == 5.0


def test_aligned_mask_comparison_endpoint_requires_alignment_confirmation():
    response = client.post(
        "/monitor/compare-aligned-masks",
        files={
            "baseline_image": ("base.png", _png_bytes(), "image/png"),
            "follow_up_image": ("follow.png", _png_bytes(), "image/png"),
            "baseline_mask": ("base-mask.png", _mask_bytes(20), "image/png"),
            "follow_up_mask": ("follow-mask.png", _mask_bytes(40), "image/png"),
        },
        data={
            "baseline_date": "2026-12-01",
            "follow_up_date": "2026-12-05",
            "sequence_id": "wheat-001",
            "alignment_confirmed": "false",
        },
    )
    assert response.status_code == 422

def test_aligned_mask_comparison_endpoint_rejects_malformed_upload():
    response = client.post(
        "/monitor/compare-aligned-masks",
        files={
            "baseline_image": ("base.png", b"not-an-image", "image/png"),
            "follow_up_image": ("follow.png", _png_bytes(), "image/png"),
            "baseline_mask": ("base-mask.png", _mask_bytes(20), "image/png"),
            "follow_up_mask": ("follow-mask.png", _mask_bytes(40), "image/png"),
        },
        data={
            "baseline_date": "2026-12-01",
            "follow_up_date": "2026-12-05",
            "sequence_id": "wheat-001",
            "alignment_confirmed": "true",
        },
    )
    # Malformed image bytes are rejected as a bad request before mask comparison.
    assert response.status_code == 400


def test_aligned_mask_comparison_endpoint_rejects_mismatched_dimensions():
    response = client.post(
        "/monitor/compare-aligned-masks",
        files={
            "baseline_image": ("base.png", _png_bytes(), "image/png"),
            "follow_up_image": ("follow.png", _png_bytes(size=(10, 10)), "image/png"),
            "baseline_mask": ("base-mask.png", _mask_bytes(20), "image/png"),
            "follow_up_mask": ("follow-mask.png", _mask_bytes(40), "image/png"),
        },
        data={
            "baseline_date": "2026-12-01",
            "follow_up_date": "2026-12-05",
            "sequence_id": "wheat-001",
            "alignment_confirmed": "true",
        },
    )
    assert response.status_code == 422
