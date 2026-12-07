"""Reasoning agent: combine diagnosis, explicit context and traceable evidence."""
from __future__ import annotations

from datetime import date, timedelta

from crop_disease.services.retrieval import retrieve_evidence
from crop_disease.services.weather import fetch_daily_weather
from crop_disease.state import CropWorkflowState


async def reasoning_agent(state: CropWorkflowState) -> CropWorkflowState:
    diagnosis = state.get("diagnosis")
    if not diagnosis:
        return {
            "status": "reasoning_blocked",
            "messages": ["Reasoning requires a vision prediction first."],
        }

    crop = state.get("crop_name") or diagnosis.get("crop")
    disease = diagnosis.get("disease")
    if not crop or not disease:
        return {
            "status": "reasoning_blocked",
            "messages": ["Crop and disease labels are required before evidence retrieval."],
        }

    evidence = retrieve_evidence(crop, disease)
    specific = [
        item for item in evidence
        if item.get("scope") == "crop_disease"
        and str(item.get("crop", "")).casefold() == str(crop).casefold()
        and str(item.get("disease", "")).casefold() == str(disease).casefold()
        and item.get("url") and item.get("publisher")
        and item.get("treatment_authorization") is True
        and item.get("review_status") == "reviewed_full_text"
    ]
    general = [item for item in evidence if item.get("scope") == "general"]

    weather_context = state.get("weather_context")
    messages = []
    latitude, longitude = state.get("latitude"), state.get("longitude")
    observation_date = state.get("observation_date")
    if latitude is not None and longitude is not None and observation_date:
        try:
            day = date.fromisoformat(observation_date)
            weather_context = await fetch_daily_weather(
                latitude, longitude, day - timedelta(days=6), day
            )
            messages.append("NASA POWER weather context retrieved for the explicitly supplied coordinates and dates.")
        except (ValueError, TypeError):
            messages.append("Weather context was not retrieved: check the supplied coordinates and observation date.")
        except Exception as exc:
            messages.append(f"Weather context unavailable ({type(exc).__name__}); no weather-based inference was made.")

    if not specific:
        return {
            "retrieved_evidence": general,
            "evidence_status": "disease_specific_evidence_missing",
            "weather_context": weather_context or {},
            "status": "evidence_insufficient",
            "messages": messages + [
                f"No verified crop- and disease-specific source was found for {crop} — {disease}.",
                "General IPM references are context only and cannot authorize a treatment recommendation.",
            ],
        }

    summary = {
        "crop": crop,
        "disease": disease,
        "growth_stage": state.get("growth_stage"),
        "location": state.get("location"),
        "weather_available": bool(weather_context),
        "specific_source_count": len(specific),
        "general_source_count": len(general),
        "limitations": [
            "A classifier prediction is not a laboratory-confirmed diagnosis.",
            "Weather association does not establish disease causation.",
            "Recommendations must be checked against local extension guidance.",
        ],
    }
    return {
        "retrieved_evidence": specific + general,
        "evidence_status": "disease_specific_evidence_available",
        "reasoning_summary": summary,
        "weather_context": weather_context or {},
        "status": "reasoning_complete",
        "messages": messages + [
            f"Retrieved {len(specific)} crop- and disease-specific source(s) and {len(general)} general context source(s)."
        ],
    }
