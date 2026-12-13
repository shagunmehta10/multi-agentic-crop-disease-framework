"""Internal integration tests for the active AgroMind dataset workflow.

Only external boundaries are stubbed: model inference and evidence retrieval.
The real LangGraph nodes, treatment gate, report builder, SQLite persistence,
and FastAPI route are exercised together.
"""
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from crop_disease.api import app


def _install_test_boundaries(monkeypatch, tmp_path, *, authorized):
    import crop_disease.agents.vision as vision
    import crop_disease.agents.reasoning as reasoning

    model_path = tmp_path / "model.keras"
    class_path = tmp_path / "class_names.json"
    onnx_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"test-model-artifact")
    onnx_path.write_bytes(b"test-onnx-artifact")
    class_path.write_text(
        json.dumps(["Tomato___Early_blight"]), encoding="utf-8"
    )

    monkeypatch.setattr(vision, "_download_model_artifacts", lambda: None)
    monkeypatch.setattr(
        vision, "_model_paths", lambda: (model_path, class_path)
    )
    monkeypatch.setattr(vision, "_onnx_model_path", lambda: onnx_path)
    # Deliberately stub only the ML inference boundary. The real Vision Agent
    # still validates and transforms the returned class into shared state.
    monkeypatch.setattr(
        vision, "_predict",
        lambda image_path, model_path, class_path: (
            "Tomato___Early_blight", 0.91
        ),
    )

    source = {
        "id": "integration-source-1",
        "title": "Tomato early blight integrated test reference",
        "publisher": "Agricultural Extension Test Fixture",
        "url": "https://example.org/agronomy/tomato-early-blight",
        "scope": "crop_disease",
        "crop": "Tomato",
        "disease": "Early blight",
        "region": "global",
        "review_status": "reviewed_full_text",
        "treatment_authorization": authorized,
        "treatment_authorization_scope": (
            "cultural_guidance_only" if authorized else None
        ),
        "cultural_guidance": (
            ["Remove heavily affected plant debris and seek local extension advice."]
            if authorized else []
        ),
    }
    monkeypatch.setattr(reasoning, "retrieve_evidence", lambda crop, disease: [source])


@pytest.mark.parametrize(
    ("authorized", "expected_treatment"),
    [
        (True, "treatment_requires_review"),
        (False, "treatment_blocked"),
    ],
)
def test_dataset_to_agents_report_and_database_integration(
    monkeypatch, tmp_path, authorized, expected_treatment
):
    import crop_disease.api as api
    import crop_disease.workflow as workflow_module

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("CROP_DISEASE_DB_PATH", str(tmp_path / "integration.sqlite3"))

    image_dir = tmp_path / "images" / "Tomato___Early_blight"
    image_dir.mkdir(parents=True)
    image_path = image_dir / "sample.png"
    Image.new("RGB", (256, 256), (80, 140, 60)).save(image_path)
    manifest = {
        "dataset": "geraldmc/plantvillage-tiny",
        "revision": "v0.1.0",
        "source_split": "test metadata field; only held-out rows are selected",
        "use": "research_prototype_smoke_test_only_not_independent_accuracy_validation",
        "selected_files": [str(image_path.resolve())],
        "class_names_matched": ["Tomato___Early_blight"],
        "sampling": "crop-round-robin-v2; one per crop family before additional classes within a crop",
    }
    (tmp_path / "images" / "dataset_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    monkeypatch.setattr(workflow_module, "DEFAULT_IMAGE_DATASET_DIR", tmp_path / "images")
    monkeypatch.setattr(api, "DEFAULT_IMAGE_DATASET_DIR", tmp_path / "images")
    _install_test_boundaries(monkeypatch, tmp_path, authorized=authorized)
    real_batch_runner = workflow_module.run_dataset_vision_batch

    # Route through the real batch runner while injecting an isolated dataset
    # directory. No production files or live service are touched.
    monkeypatch.setattr(
        api, "run_dataset_vision_batch",
        lambda limit, offset=0: real_batch_runner(
            root=None, limit=limit, offset=offset
        ),
    )

    client = TestClient(app)
    response = client.post("/workflow/run?limit=1&offset=0")
    assert response.status_code == 200
    payload = response.json()

    assert payload["status"] == "completed"
    assert payload["images_processed"] == 1
    assert payload["database_status"]["connected"] is True
    assert payload["database_status"]["backend"] == "sqlite"
    assert payload["database_status"]["saved_cases_returned"] == 1

    outcome = payload["results"][0]
    assert outcome["diagnosis"]["crop"] == "Tomato"
    assert outcome["diagnosis"]["disease"] == "Early blight"
    assert outcome["evidence_status"] == "disease_specific_evidence_available"
    assert outcome["reasoning_summary"]["crop"] == "Tomato"
    assert outcome["treatment_status"] == expected_treatment
    assert outcome["monitoring_status"] == "deferred"

    case_id = outcome["case_id"]
    detail = client.get(f"/cases/{case_id}")
    assert detail.status_code == 200
    saved = detail.json()
    assert saved["report"]["diagnosis"]["disease"] == "Early blight"
    assert saved["report"]["treatment"]["status"] == expected_treatment
    assert saved["report"]["treatment"]["chemical_dosages_generated"] is False
    assert saved["report"]["monitoring"]["status"] == "deferred"

    # The same source image must not create a duplicate report on a second run.
    second = client.post("/workflow/run?limit=1&offset=0")
    assert second.status_code == 200
    assert second.json()["images_processed"] == 0
    assert second.json()["status"] == "already_processed"
    assert second.json()["database_status"]["saved_cases_returned"] == 1


def test_real_vision_agent_rejects_low_confidence_before_reasoning(
    monkeypatch, tmp_path
):
    import crop_disease.agents.vision as vision
    from crop_disease.workflow import workflow

    model_path = tmp_path / "model.keras"
    class_path = tmp_path / "class_names.json"
    onnx_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"model")
    onnx_path.write_bytes(b"onnx")
    class_path.write_text(
        json.dumps(["Tomato___Early_blight"]), encoding="utf-8"
    )
    image_path = tmp_path / "leaf.png"
    Image.new("RGB", (64, 64), (80, 140, 60)).save(image_path)

    monkeypatch.setattr(vision, "_download_model_artifacts", lambda: None)
    monkeypatch.setattr(vision, "_model_paths", lambda: (model_path, class_path))
    monkeypatch.setattr(vision, "_onnx_model_path", lambda: onnx_path)
    monkeypatch.setattr(
        vision, "_predict",
        lambda image_path, model_path, class_path: (
            "Tomato___Early_blight", 0.30
        ),
    )

    result = workflow.invoke({
        "image_path": str(image_path),
        "dataset_source": str(image_path),
        "messages": [],
    })
    assert result["status"] == "low_confidence_review"
    assert "diagnosis" not in result
    assert result.get("treatment_plan") is None
    assert result["case_report"]["diagnosis"] is None
