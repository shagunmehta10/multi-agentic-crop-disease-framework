from crop_disease.agents.monitoring import monitoring_agent


def test_monitoring_waits_for_follow_up():
    result = monitoring_agent({"observation_date": "2026-12-01"})
    assert result["status"] == "awaiting_follow_up"


def test_monitoring_rejects_invalid_follow_up_date():
    result = monitoring_agent({
        "observation_date": "2026-12-01",
        "follow_up": {"observed_on": "not-a-date", "reported_trend": "worsening"},
    })
    assert result["status"] == "follow_up_invalid"


def test_monitoring_requires_follow_up_after_baseline():
    result = monitoring_agent({
        "observation_date": "2026-12-01",
        "follow_up": {"observed_on": "2026-12-01", "reported_trend": "stable"},
    })
    assert result["status"] == "follow_up_invalid"


def test_worsening_report_requests_reassessment():
    result = monitoring_agent({
        "observation_date": "2026-12-01",
        "follow_up": {"observed_on": "2026-12-05", "reported_trend": "worsening"},
    })
    assert result["status"] == "reassessment_required"
    assert "automated progression score" in result["messages"][1]


def test_stable_report_is_recorded_as_user_reported():
    result = monitoring_agent({
        "observation_date": "2026-12-01",
        "follow_up": {"observed_on": "2026-12-05", "reported_trend": "stable"},
    })
    assert result["status"] == "follow_up_recorded"
    assert result["follow_up"]["validated_date"] == "2026-12-05"
