import pytest

from crop_disease.workflow import build_workflow, discover_dataset_images


def test_dataset_image_discovery_uses_existing_files_only(tmp_path):
    (tmp_path / "Tomato___Early_blight").mkdir()
    (tmp_path / "Tomato___Early_blight" / "leaf.jpg").write_bytes(b"image")
    (tmp_path / "Tomato___Early_blight" / "notes.txt").write_text("not an image")
    found = discover_dataset_images(tmp_path)
    assert len(found) == 1
    assert found[0].name == "leaf.jpg"


def test_dataset_image_discovery_respects_limit(tmp_path):
    for name in ("a.jpg", "b.png", "c.webp"):
        (tmp_path / name).write_bytes(b"image")
    assert len(discover_dataset_images(tmp_path, limit=2)) == 2


@pytest.mark.asyncio
async def test_monitoring_worsening_reenters_reasoning_once(monkeypatch):
    import crop_disease.workflow as module

    calls = {"reasoning": 0, "treatment": 0}

    def fake_vision(state):
        return {"diagnosis": {"crop": "Tomato", "disease": "Early blight"}, "messages": []}

    async def fake_reasoning(state):
        calls["reasoning"] += 1
        return {
            "evidence_status": "disease_specific_evidence_available",
            "retrieved_evidence": [{
                "id": "reviewed", "title": "Tomato guide", "scope": "crop_disease",
                "crop": "Tomato", "disease": "Early blight", "publisher": "Extension",
                "url": "https://example.org/guide", "treatment_authorization": True,
                "review_status": "reviewed_full_text",
            }],
            "messages": [],
        }

    def fake_treatment(state):
        calls["treatment"] += 1
        return {
            "status": "treatment_requires_review",
            "treatment_plan": {"status": "treatment_requires_review", "requires_expert_review": True},
            "messages": [],
        }

    def fake_monitoring(state):
        if not state.get("follow_up"):
            return {"status": "awaiting_follow_up", "messages": []}
        return {"status": "reassessment_required", "follow_up": state["follow_up"], "messages": []}

    monkeypatch.setattr(module, "vision_agent", fake_vision)
    monkeypatch.setattr(module, "reasoning_agent", fake_reasoning)
    monkeypatch.setattr(module, "treatment_agent", fake_treatment)
    monkeypatch.setattr(module, "monitoring_agent", fake_monitoring)

    result = await build_workflow().ainvoke({
        "image_path": "dataset/leaf.jpg",
        "follow_up": {"reported_trend": "worsening", "observed_on": "2026-12-08"},
        "messages": [],
    })
    assert calls["reasoning"] == 2
    assert calls["treatment"] == 2
    assert result["feedback_retry_count"] == 1
