from crop_disease.agents.reasoning import reasoning_agent


def test_reasoning_uses_only_curated_evidence(monkeypatch):
    monkeypatch.setattr(
        "crop_disease.agents.reasoning.retrieve_evidence",
        lambda *_args: [],
    )

    result = reasoning_agent({
        "diagnosis": {"crop": "Tomato", "disease": "Early blight"},
    })

    assert result["status"] == "evidence_insufficient"
    assert result["evidence_status"] == "disease_specific_evidence_missing"
    assert result["retrieved_evidence"] == []
    assert result["reasoning_summary"]["specific_source_count"] == 0
    assert result["reasoning_summary"]["verified_treatment_source_count"] == 0


def test_reasoning_accepts_exact_reviewed_source_from_curated_evidence(monkeypatch):
    source = {
        "id": "extension-full-text",
        "title": "Tomato — Early blight",
        "crop": "Tomato",
        "disease": "Early blight",
        "scope": "crop_disease",
        "publisher": "Agricultural Extension",
        "url": "https://example.org/tomato-early-blight",
        "treatment_authorization": True,
        "treatment_authorization_scope": "cultural_guidance_only",
        "review_status": "reviewed_full_text",
    }
    monkeypatch.setattr(
        "crop_disease.agents.reasoning.retrieve_evidence",
        lambda *_args: [source],
    )

    result = reasoning_agent({
        "diagnosis": {"crop": "Tomato", "disease": "Early blight"},
    })

    assert result["evidence_status"] == "disease_specific_evidence_available"
    assert result["retrieved_evidence"] == [source]
    assert result["reasoning_summary"]["specific_source_count"] == 1
    assert result["reasoning_summary"]["reviewed_source_count"] == 1
    assert result["reasoning_summary"]["verified_treatment_source_count"] == 1
