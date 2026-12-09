from crop_disease.agents.monitoring import monitoring_agent

def test_monitoring_does_not_wait_for_manual_farmer_update():
    result=monitoring_agent({"diagnosis":{"crop":"Wheat","disease":"Leaf rust"}})
    assert result["status"]=="monitoring_unavailable_missing_location"
    assert result["monitoring"]["risk_score_generated"] is False

def test_monitoring_attaches_weather_as_context_without_risk_score():
    result=monitoring_agent({"latitude":30.7,"longitude":76.8,"diagnosis":{"crop":"Wheat","disease":"Leaf rust"},"weather_context":{"source":{"id":"nasa_power"},"observations":[]}})
    assert result["status"]=="weather_context_only"
    assert result["monitoring"]["disease_weather_match"]["validated_thresholds_available"] is False
    assert result["monitoring"]["risk_score_generated"] is False

def test_monitoring_rejects_invalid_legacy_follow_up_date():
    result=monitoring_agent({"observation_date":"2026-12-01","follow_up":{"observed_on":"not-a-date","reported_trend":"worsening"}})
    assert result["status"]=="follow_up_invalid"

def test_worsening_legacy_follow_up_requests_expert_reassessment():
    result=monitoring_agent({"observation_date":"2026-12-01","follow_up":{"observed_on":"2026-12-05","reported_trend":"worsening"}})
    assert result["status"]=="reassessment_required"
    assert "automated progression score" in result["messages"][1]
