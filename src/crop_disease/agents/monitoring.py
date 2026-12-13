"""Monitoring status independent of manual farmer updates."""
from __future__ import annotations
from datetime import date

ALLOWED_TRENDS = {"improving", "stable", "worsening", "uncertain"}

def monitoring_agent(state):
    follow_up = state.get("follow_up")
    if not follow_up:
        return {
            "status": "monitoring_deferred",
            "monitoring_status": "deferred",
            "monitoring": {
                "mode": "deferred",
                "status": "deferred",
                "message": "Automated progression monitoring is not active in this release. No external weather service or inferred location is used.",
                "risk_score_generated": False,
            },
            "messages": ["Monitoring is deferred. Disease progression is not estimated in this phase."],
        }
    # Keep the old endpoint compatible with historical user-submitted records.
    observed_on, trend = follow_up.get("observed_on"), str(follow_up.get("reported_trend", "")).lower()
    if not observed_on:
        return {"status": "follow_up_invalid", "monitoring_status": "follow_up_invalid",
                "messages": ["Follow-up observation date is required."]}
    try:
        follow_up_date = date.fromisoformat(observed_on)
    except (TypeError, ValueError):
        return {"status": "follow_up_invalid", "monitoring_status": "follow_up_invalid",
                "messages": ["Follow-up date must use YYYY-MM-DD format."]}
    baseline_date = state.get("observation_date")
    if baseline_date:
        try:
            if follow_up_date <= date.fromisoformat(baseline_date):
                return {"status": "follow_up_invalid", "monitoring_status": "follow_up_invalid",
                        "messages": ["Follow-up date must be later than the original observation date."]}
        except (TypeError, ValueError):
            return {"status": "follow_up_invalid", "monitoring_status": "follow_up_invalid",
                    "messages": ["Original observation date is invalid; progression cannot be ordered."]}
    if trend not in ALLOWED_TRENDS:
        return {"status": "follow_up_received", "monitoring_status": "follow_up_received",
                "messages": ["Legacy farmer-reported follow-up received; this is not an automated image comparison."]}
    if trend in {"worsening", "uncertain"}:
        return {"status": "reassessment_required", "monitoring_status": "reassessment_required",
                "follow_up": {**follow_up, "validated_date": follow_up_date.isoformat()},
                "messages": [f"User-reported trend is {trend}; request reassessment by a qualified agricultural expert.",
                             "No automated progression score or causal conclusion was generated."]}
    return {"status": "follow_up_recorded", "monitoring_status": "follow_up_recorded",
            "follow_up": {**follow_up, "validated_date": follow_up_date.isoformat()},
            "messages": [f"Legacy user-reported trend ({trend}) recorded for {follow_up_date.isoformat()}",
                         "This is not a model-verified comparison of follow-up images."]}
