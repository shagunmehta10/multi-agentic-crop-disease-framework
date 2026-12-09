"""Monitoring status independent of manual farmer updates."""
from __future__ import annotations
from datetime import date
from crop_disease.services.weather import disease_weather_indicators, fetch_nasa_power_daily, WeatherDataError

ALLOWED_TRENDS = {"improving", "stable", "worsening", "uncertain"}

def monitoring_agent(state):
    follow_up = state.get("follow_up")
    if not follow_up:
        diagnosis = state.get("diagnosis") or {}
        latitude, longitude = state.get("latitude"), state.get("longitude")
        weather = state.get("weather_context")
        if latitude is not None and longitude is not None and not weather:
            try:
                weather = fetch_nasa_power_daily(float(latitude), float(longitude))
            except (WeatherDataError, ValueError):
                weather = None
        if latitude is None or longitude is None:
            return {
                "status": "monitoring_unavailable_missing_location",
                "monitoring_status": "monitoring_unavailable_missing_location",
                "monitoring": {
                    "mode": "autonomous_weather_context",
                    "status": "monitoring_unavailable_missing_location",
                    "message": "No verified field coordinates are attached to this case. AgroMind will not guess a location or attach unrelated weather data.",
                    "weather_source": "NASA POWER", "risk_score_generated": False,
                },
                "messages": ["Autonomous monitoring does not require farmer updates, but verified field coordinates are required for weather matching."],
            }
        if not weather:
            return {
                "status": "monitoring_weather_not_retrieved",
                "monitoring_status": "monitoring_weather_not_retrieved",
                "monitoring": {
                    "mode": "autonomous_weather_context", "status": "monitoring_weather_not_retrieved",
                    "message": "Verified coordinates exist, but NASA POWER weather observations could not be retrieved for this run.",
                    "risk_score_generated": False,
                },
                "messages": ["Weather context is unavailable for this run; no disease progression claim was made."],
            }
        indicators = disease_weather_indicators(diagnosis.get("crop"), diagnosis.get("disease"))
        return {
            "status": "weather_context_only", "monitoring_status": "weather_context_only",
            "monitoring": {
                "mode": "autonomous_weather_context", "status": "weather_context_only",
                "weather": weather, "disease_weather_match": indicators,
                "risk_score_generated": False,
                "message": "Weather observations are contextual evidence only. No disease confirmation, progression score or treatment authorization was generated.",
            },
            "messages": ["Weather context attached. Disease-specific thresholds require validation before a risk score can be produced."],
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
