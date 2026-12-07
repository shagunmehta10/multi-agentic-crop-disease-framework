import pytest

from crop_disease.workflow import build_workflow


@pytest.mark.asyncio
async def test_workflow_stops_when_disease_specific_evidence_is_missing(monkeypatch):
    import crop_disease.workflow as workflow_module

    def fake_vision(state):
        return {
            "diagnosis": {"crop": "Tomato", "disease": "Early blight", "confidence": 0.91},
            "status": "diagnosis_generated",
            "messages": [],
        }

    async def fake_reasoning(state):
        return {
            "evidence_status": "disease_specific_evidence_missing",
            "retrieved_evidence": [],
            "status": "evidence_insufficient",
            "messages": ["No disease-specific source."],
        }

    monkeypatch.setattr(workflow_module, "vision_agent", fake_vision)
    monkeypatch.setattr(workflow_module, "reasoning_agent", fake_reasoning)
    result = await build_workflow().ainvoke({"image_path": "synthetic.png", "messages": []})
    assert result["status"] == "evidence_insufficient"
    assert "treatment_plan" not in result


@pytest.mark.asyncio
async def test_workflow_routes_to_expert_review_when_matching_evidence_exists(monkeypatch):
    import crop_disease.workflow as workflow_module

    def fake_vision(state):
        return {
            "diagnosis": {"crop": "Tomato", "disease": "Early blight", "confidence": 0.91},
            "status": "diagnosis_generated",
            "messages": [],
        }

    async def fake_reasoning(state):
        return {
            "evidence_status": "disease_specific_evidence_available",
            "retrieved_evidence": [{
                "id": "source-1", "title": "Tomato early blight guide",
                "scope": "crop_disease", "crop": "Tomato", "disease": "Early blight",
                "publisher": "Extension service", "url": "https://example.org/source",
                "treatment_authorization": True, "review_status": "reviewed_full_text",
            }],
            "status": "reasoning_complete",
            "messages": [],
        }

    monkeypatch.setattr(workflow_module, "vision_agent", fake_vision)
    monkeypatch.setattr(workflow_module, "reasoning_agent", fake_reasoning)
    result = await build_workflow().ainvoke({"image_path": "synthetic.png", "messages": []})
    assert result["status"] == "awaiting_follow_up"
    assert result["treatment_plan"]["requires_expert_review"] is True
    assert result["treatment_plan"]["chemical_dosages_generated"] is False
