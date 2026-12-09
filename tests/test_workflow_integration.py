import pytest

from crop_disease.workflow import build_workflow


@pytest.mark.asyncio
async def test_workflow_records_blocked_treatment_and_monitoring_when_evidence_is_missing(monkeypatch):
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
    assert result["treatment_status"] == "treatment_blocked"
    assert result["monitoring_status"] == "monitoring_unavailable_missing_location"
    assert result["treatment_plan"]["status"] == "treatment_blocked"
    assert result["case_report"]["diagnosis"]["crop"] == "Tomato"
    assert result["case_report"]["treatment"]["status"] == "treatment_blocked"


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
    assert result["status"] == "monitoring_unavailable_missing_location"
    assert result["treatment_plan"]["requires_expert_review"] is True
    assert result["treatment_plan"]["chemical_dosages_generated"] is False
    assert result["case_report"]["treatment"]["requires_expert_review"] is True
    assert result["case_report"]["evidence"]["sources"][0]["matches_predicted_crop_and_disease"] is True


@pytest.mark.asyncio
async def test_workflow_stops_when_vision_has_no_usable_diagnosis(monkeypatch):
    import crop_disease.workflow as workflow_module

    def fake_vision(state):
        return {"status": "low_confidence_review", "messages": ["Review required."]}

    async def fail_reasoning(state):
        raise AssertionError("Reasoning must not run without a diagnosis.")

    monkeypatch.setattr(workflow_module, "vision_agent", fake_vision)
    monkeypatch.setattr(workflow_module, "reasoning_agent", fail_reasoning)
    result = await build_workflow().ainvoke({"image_path": "synthetic.png", "messages": []})
    assert result["status"] == "low_confidence_review"
    assert "treatment_plan" not in result
    assert result["case_report"]["diagnosis"] is None


@pytest.mark.asyncio
async def test_workflow_runs_monitoring_even_when_treatment_gate_returns_no_plan(monkeypatch):
    import crop_disease.workflow as workflow_module

    def fake_vision(state):
        return {"diagnosis": {"crop": "Tomato", "disease": "Early blight"}, "messages": []}

    async def fake_reasoning(state):
        return {"evidence_status": "disease_specific_evidence_available", "messages": []}

    def fail_treatment(state):
        return {"status": "treatment_blocked", "messages": ["No qualified source."]}

    def record_monitoring(state):
        return {"status": "monitoring_unavailable_missing_location", "monitoring_status": "monitoring_unavailable_missing_location"}

    monkeypatch.setattr(workflow_module, "vision_agent", fake_vision)
    monkeypatch.setattr(workflow_module, "reasoning_agent", fake_reasoning)
    monkeypatch.setattr(workflow_module, "treatment_agent", fail_treatment)
    monkeypatch.setattr(workflow_module, "monitoring_agent", record_monitoring)
    result = await build_workflow().ainvoke({"image_path": "synthetic.png", "messages": []})
    assert result["monitoring_status"] == "monitoring_unavailable_missing_location"


@pytest.mark.asyncio
async def test_workflow_preserves_blocked_treatment_status(monkeypatch):
    import crop_disease.workflow as workflow_module

    def fake_vision(state):
        return {"diagnosis": {"crop": "Tomato", "disease": "Early blight"}, "messages": []}

    async def fake_reasoning(state):
        return {"evidence_status": "disease_specific_evidence_available", "messages": []}

    def blocked_treatment(state):
        return {
            "status": "treatment_blocked",
            "treatment_status": "treatment_blocked",
            "treatment_plan": {"status": "treatment_blocked", "requires_expert_review": True},
            "messages": ["No verified source."],
        }

    def record_monitoring(state):
        return {"status": "monitoring_unavailable_missing_location", "monitoring_status": "monitoring_unavailable_missing_location"}

    monkeypatch.setattr(workflow_module, "vision_agent", fake_vision)
    monkeypatch.setattr(workflow_module, "reasoning_agent", fake_reasoning)
    monkeypatch.setattr(workflow_module, "treatment_agent", blocked_treatment)
    monkeypatch.setattr(workflow_module, "monitoring_agent", record_monitoring)
    result = await build_workflow().ainvoke({"image_path": "synthetic.png", "messages": []})
    assert result["treatment_status"] == "treatment_blocked"
    assert result["monitoring_status"] == "monitoring_unavailable_missing_location"
    assert result["treatment_plan"]["status"] == "treatment_blocked"
    assert result["case_report"]["treatment"]["status"] == "treatment_blocked"
