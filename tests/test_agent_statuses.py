from crop_disease.agents.monitoring import monitoring_agent
from crop_disease.agents.treatment import treatment_agent


def test_monitoring_reports_its_own_status_without_follow_up():
    result = monitoring_agent({})
    assert result["status"] == "monitoring_unavailable_missing_location"
    assert result["monitoring_status"] == "monitoring_unavailable_missing_location"


def test_monitoring_reports_invalid_follow_up_status():
    result = monitoring_agent({"follow_up": {"observed_on": "not-a-date"}})
    assert result["monitoring_status"] == "follow_up_invalid"


def test_monitoring_reports_worsening_as_reassessment_required():
    result = monitoring_agent({
        "observation_date": "2026-12-01",
        "follow_up": {"observed_on": "2026-12-08", "reported_trend": "worsening"},
    })
    assert result["monitoring_status"] == "reassessment_required"


def test_treatment_block_reports_separate_treatment_status():
    result = treatment_agent({
        "diagnosis": {"crop": "Tomato", "disease": "Early blight"},
        "evidence_status": "disease_specific_evidence_missing",
        "retrieved_evidence": [],
    })
    assert result["status"] == "treatment_blocked"
    assert result["treatment_status"] == "treatment_blocked"
