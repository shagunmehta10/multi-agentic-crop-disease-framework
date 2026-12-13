from crop_disease.agents.monitoring import monitoring_agent


def test_monitoring_is_explicitly_deferred_without_weather_api():
    result = monitoring_agent({"diagnosis": {"crop": "Wheat", "disease": "Leaf rust"}})
    assert result["status"] == "monitoring_deferred"
    assert result["monitoring_status"] == "deferred"
    assert result["monitoring"]["risk_score_generated"] is False
    assert "weather" not in result["monitoring"]


def test_monitoring_ignores_legacy_weather_context():
    result = monitoring_agent({
        "latitude": 30.7,
        "longitude": 76.8,
        "diagnosis": {"crop": "Wheat", "disease": "Leaf rust"},
        "weather_context": {"source": {"id": "legacy"}, "observations": []},
    })
    assert result["status"] == "monitoring_deferred"
    assert "weather" not in result["monitoring"]


def test_monitoring_rejects_invalid_legacy_follow_up_date():
    result = monitoring_agent({"observation_date": "2026-12-01", "follow_up": {"observed_on": "not-a-date", "reported_trend": "worsening"}})
    assert result["status"] == "follow_up_invalid"


def test_worsening_legacy_follow_up_requests_expert_reassessment():
    result = monitoring_agent({"observation_date": "2026-12-01", "follow_up": {"observed_on": "2026-12-05", "reported_trend": "worsening"}})
    assert result["status"] == "reassessment_required"
    assert "automated progression score" in result["messages"][1]
