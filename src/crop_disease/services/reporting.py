"""Build a stable, traceable case report from the shared workflow state."""
from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

from crop_disease.services.retrieval import validate_document

REPORT_SCHEMA_VERSION = "1.0"


def _safe_source_record(
    item: dict[str, Any],
    predicted_crop: str | None,
    predicted_disease: str | None,
) -> dict[str, Any] | None:
    """Expose citation metadata only; never copy arbitrary retrieved source text."""
    if not validate_document(item):
        return None
    url = str(item["url"])
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    record: dict[str, Any] = {
        "id": item["id"],
        "title": item["title"],
        "publisher": item["publisher"],
        "url": url,
        "scope": item["scope"],
    }
    for field in ("region", "source_type", "retrieval_method"):
        value = item.get(field)
        if isinstance(value, str) and value.strip():
            record[field] = value.strip()
    score = item.get("retrieval_score")
    if isinstance(score, (int, float)) and not isinstance(score, bool):
        record["retrieval_score"] = float(score)
    if item.get("scope") == "crop_disease":
        record["matches_predicted_crop_and_disease"] = bool(
            predicted_crop
            and predicted_disease
            and str(item.get("crop", "")).casefold() == predicted_crop.casefold()
            and str(item.get("disease", "")).casefold() == predicted_disease.casefold()
        )
        record["treatment_authorized_by_record"] = item.get("treatment_authorization") is True
        record["review_status"] = item.get("review_status", "not_specified")
    return record


def build_case_report(state: dict[str, Any]) -> dict[str, Any]:
    """Create a JSON-safe report without turning model outputs into diagnoses."""
    diagnosis = state.get("diagnosis")
    diagnosis_report = None
    if isinstance(diagnosis, dict):
        diagnosis_report = {
            key: diagnosis[key]
            for key in (
                "class_name", "crop", "disease", "confidence",
                "score_interpretation", "model", "dataset",
            )
            if key in diagnosis
        }
        diagnosis_report["interpretation"] = (
            "Research model prediction only; not a confirmed diagnosis."
        )

    # Reasoning records the canonical crop/disease labels actually used for exact evidence retrieval.
    # Prefer those labels over the display labels in the vision payload so citation matching
    # uses the same normalized inputs as the evidence gate.
    reasoning_summary = state.get("reasoning_summary") or {}
    predicted_crop = reasoning_summary.get("crop") or (diagnosis.get("crop") if isinstance(diagnosis, dict) else None)
    predicted_disease = reasoning_summary.get("disease") or (diagnosis.get("disease") if isinstance(diagnosis, dict) else None)
    source_records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in state.get("retrieved_evidence") or []:
        if not isinstance(item, dict):
            continue
        safe = _safe_source_record(item, predicted_crop, predicted_disease)
        if safe is None or safe["id"] in seen_ids:
            continue
        seen_ids.add(safe["id"])
        source_records.append(safe)

    plan = state.get("treatment_plan")
    treatment_report = None
    if isinstance(plan, dict):
        treatment_report = {
            "status": plan.get("status", "not_specified"),
            "requires_expert_review": bool(plan.get("requires_expert_review", True)),
            "reason": plan.get("reason"),
            "source_count": plan.get("source_count", 0),
            "chemical_dosages_generated": bool(plan.get("chemical_dosages_generated", False)),
        }

    context_report = {
        "growth_stage": state.get("growth_stage"),
        "location": state.get("location"),
        "dataset_source": state.get("dataset_source"),
        "sequence_id": state.get("sequence_id"),
        "treatment_history_count": len(state.get("treatment_history") or []),
    }

    follow_up = state.get("follow_up")
    follow_up_report = None
    if isinstance(follow_up, dict):
        follow_up_report = {
            key: follow_up[key]
            for key in ("observed_on", "validated_date", "reported_trend")
            if key in follow_up
        }
        follow_up_report["source"] = "user_reported"
        follow_up_report["interpretation"] = (
            "Not an automated image comparison or validated disease-progression score."
        )

    observation = {
        "observed_at": state.get("observed_at"),
        "observation_date": state.get("observation_date"),
        "timezone": state.get("timezone"),
        "latitude": state.get("latitude"),
        "longitude": state.get("longitude"),
        "altitude_m": state.get("altitude"),
        "location_accuracy_m": state.get("location_accuracy_m"),
    }
    observation = {key: value for key, value in observation.items() if value is not None}
    image_quality = state.get("image_quality")
    observation_date = state.get("observation_date")
    monitoring_plan = None
    if observation_date:
        from datetime import date, timedelta
        baseline = date.fromisoformat(observation_date)
        monitoring_plan = {
            "window_days": 7,
            "start_date": baseline.isoformat(),
            "end_date": (baseline + timedelta(days=7)).isoformat(),
            "description": "Seven-day observation window. Re-photograph the same plant and leaf area around Day 3 and Day 7. A new image is required at each checkpoint; this plan does not infer future disease change.",
            "checkpoints": [
                {"day": 3, "label": "Early check", "date": (baseline + timedelta(days=3)).isoformat(), "action": "Compare the next dated observation for the same dataset sequence and consult an expert if symptoms worsen."},
                {"day": 7, "label": "Reassessment", "date": (baseline + timedelta(days=7)).isoformat(), "action": "Review the next comparable dataset observation. Seek local agricultural advice before treatment."},
            ],
            "status": "awaiting_follow_up_image",
        }

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "observation": observation,
        "image_quality": image_quality,
        "monitoring_plan": monitoring_plan,
        "monitoring": state.get("monitoring") or {
            "status": state.get("monitoring_status", "not_evaluated"),
            "mode": "autonomous_weather_context",
            "risk_score_generated": False,
        },
        "status": state.get("status", "unknown"),
        "diagnosis": diagnosis_report,
        "reasoning": state.get("reasoning_summary"),
        "evidence": {
            "status": state.get("evidence_status", "not_evaluated"),
            "source_count": len(source_records),
            "sources": source_records,
            "scope_note": (
                "Retrieved records are references, not endorsements. Only exact, "
                "reviewed crop/disease records can pass the treatment evidence gate."
            ),
        },
        "context": {key: value for key, value in context_report.items() if value is not None},
        "treatment": treatment_report,
        "follow_up": follow_up_report,
        "messages": [
            str(message) for message in (state.get("messages") or [])
            if isinstance(message, str)
        ],
        "limitations": [
            "Model predictions are not expert-confirmed diagnoses.",
            "Softmax scores are uncalibrated unless a separate calibration study establishes otherwise.",
            "Retrieved sources require regional and current applicability review.",
            "Mask-area change alone does not establish disease severity or treatment effectiveness.",
        ],
    }


def reporting_agent(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph terminal node that attaches a structured case report."""
    return {"case_report": build_case_report(state)}
