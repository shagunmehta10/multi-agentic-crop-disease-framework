from crop_disease.agents.treatment import treatment_agent


def test_treatment_block_reports_separate_treatment_status():
    result = treatment_agent({
        "diagnosis": {"crop": "Tomato", "disease": "Early blight"},
        "evidence_status": "disease_specific_evidence_missing",
        "retrieved_evidence": [],
    })
    assert result["status"] == "treatment_blocked"
    assert result["treatment_status"] == "treatment_blocked"
