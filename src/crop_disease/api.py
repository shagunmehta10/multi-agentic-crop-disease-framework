"""FastAPI endpoints for automated dataset-driven multi-agent crop intelligence."""
import json
import os
from pathlib import Path
from threading import Lock

from datetime import date
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware

from crop_disease import __version__
from crop_disease.services.database import (
    get_case, list_cases, save_case_feedback, list_case_feedback, update_case_report,
    list_processed_dataset_sources,
)
from crop_disease.services.runtime_memory import memory_status
from crop_disease.services.weather import fetch_nasa_power_daily, WeatherDataError
from crop_disease.services.dataset_catalog import inspect_dataset_directory, analyse_datasets
from crop_disease.workflow import DEFAULT_IMAGE_DATASET_DIR, discover_dataset_images, run_dataset_vision_batch
from crop_disease.agents.monitoring import monitoring_agent
from crop_disease.agents.reasoning import reasoning_agent
from crop_disease.agents.treatment import treatment_agent

_WORKFLOW_LOCK = Lock()

class FarmerFeedback(BaseModel):
    observed_on: date
    reported_trend: Literal["improving", "stable", "worsening", "uncertain"]
    notes: str | None = Field(default=None, max_length=1000)



app = FastAPI(
    title="AgroMultiAgent",
    description="Automated crop-disease analysis using dataset images, evidence retrieval and treatment safety.",
    version=__version__,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://agromultiagent.vercel.app"],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/", tags=["system"])
def api_root():
    """Provide a useful landing response instead of a confusing root 404."""
    return {
        "service": "AgroMultiAgent API",
        "status": "online",
        "version": __version__,
        "health": "/health",
        "documentation": "/docs",
        "openapi": "/openapi.json",
        "endpoints": {
            "workflow_status": "GET /workflow/status",
            "dataset_catalog": "GET /datasets",
            "dataset_registry": "GET /datasets/registry",
            "dataset_images": "GET /datasets/images",
            "dataset_analysis": "POST /datasets/analyse",
            "run_three_agents": "POST /workflow/run",
            "case_history": "GET /cases",
            "weather_daily": "GET /weather/power/daily",
        },
    }


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok", "service": "agromultiagent-api", "mode": "automated_dataset_multi_agent"}


@app.get("/system/memory", tags=["system"])
def system_memory():
    """Free, local process/container memory telemetry (psutil + cgroups)."""
    return {"status": "ok", "memory": memory_status(), "monitoring": "psutil_open_source_no_paid_service"}


def _evidence_metrics():
    """Return counts from the installed evidence files, not catalogue claims."""
    knowledge_path = Path("data/knowledge_base/agricultural_guidance.json")
    registry_path = Path("data/datasets/registry.json")
    try:
        records = json.loads(knowledge_path.read_text(encoding="utf-8")) if knowledge_path.is_file() else []
    except (OSError, json.JSONDecodeError):
        records = []
    crop_disease = [item for item in records if isinstance(item, dict) and item.get("scope") == "crop_disease"]
    reviewed = [item for item in crop_disease if item.get("review_status") == "reviewed_full_text"]
    authorised = [item for item in reviewed if item.get("treatment_authorization") is True]
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.is_file() else {}
        registry_count = len(registry.get("datasets", []))
    except (OSError, json.JSONDecodeError):
        registry_count = 0
    return {
        "installed_crop_disease_references": len(crop_disease),
        "full_text_reviewed_references": len(reviewed),
        "sources_with_treatment_scope": len(authorised),
        "catalogued_data_sources": registry_count,
    }


@app.get("/workflow/status", tags=["workflow"])
def workflow_status():
    catalog = inspect_dataset_directory()
    images = discover_dataset_images()
    processed_sources = list_processed_dataset_sources()
    processed_count = sum(
        os.path.normcase(os.path.abspath(str(path))) in processed_sources
        for path in images
    )
    return {
        "mode": "automated_dataset_multi_agent",
        "image_upload_required": False,
        "external_weather_api": True,
        "weather_provider": "NASA POWER Daily API",
        "weather_monitoring_requires_verified_coordinates": True,
        "dataset_directory": catalog["directory"],
        "dataset_files": catalog["total_files"],
        "dataset_image_directory": str(DEFAULT_IMAGE_DATASET_DIR),
        "dataset_images_available": len(images),
        "dataset_new_images_available": max(0, len(images) - processed_count),
        "dataset_processed_images": processed_count,
        "agents": ["vision", "reasoning", "treatment"],
        "shared_context": True,
        "monitoring_mode": "deferred",
        "monitoring_deferred": True,
        "manual_farmer_update_required": False,
        "evidence_metrics": _evidence_metrics(),
    }


@app.get("/weather/power/daily", tags=["weather"])
def weather_power_daily(
    latitude: float = Query(..., ge=-90, le=90),
    longitude: float = Query(..., ge=-180, le=180),
    start: date | None = Query(default=None),
    end: date | None = Query(default=None),
):
    """Return dated NASA POWER meteorological observations for a verified point."""
    try:
        return fetch_nasa_power_daily(latitude, longitude, start=start, end=end)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except WeatherDataError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/datasets", tags=["datasets"])
def dataset_catalog():
    return inspect_dataset_directory()


@app.get("/datasets/images", tags=["datasets"])
def dataset_images():
    images = discover_dataset_images()
    root = DEFAULT_IMAGE_DATASET_DIR
    return {"directory": str(root), "total_images": len(images),
            "items": [{"path": str(p), "relative_path": str(p.relative_to(root))} for p in images[:500]]}


@app.get("/datasets/registry", tags=["datasets"])
def dataset_registry():
    path = Path("data/datasets/registry.json")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Dataset registry is not installed.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/datasets/analyse", tags=["datasets"])
def dataset_analysis():
    return analyse_datasets()


@app.post("/workflow/run", tags=["workflow"])
def workflow_run(limit: int = Query(default=5, ge=1, le=25), offset: int = Query(default=0, ge=0, le=1000000)):
    # Prevent overlapping model runs from multiplying ONNX/model memory.
    if not _WORKFLOW_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A dataset analysis is already running. Wait for it to finish.")
    try:
        payload = run_dataset_vision_batch(limit=limit, offset=offset)
        payload["case_history"] = list_cases(100, 0)
        payload["database_status"] = {
            "connected": True,
            "saved_cases_returned": len(payload["case_history"]),
        }
        payload["memory_status"] = memory_status()
        return payload
    finally:
        _WORKFLOW_LOCK.release()


@app.get("/cases", tags=["history"])
def diagnosis_history(limit: int = Query(default=100, ge=1, le=100), offset: int = Query(default=0, ge=0)):
    items = list_cases(limit + 1, offset)
    has_more = len(items) > limit
    return {"items": items[:limit], "limit": limit, "offset": offset, "has_more": has_more}


@app.post("/cases/{case_id}/feedback", tags=["history"])
def submit_case_feedback(case_id: str, feedback: FarmerFeedback):
    raise HTTPException(
        status_code=410,
        detail="Manual farmer updates are disabled in this phase. The Monitoring Agent will be implemented separately later.",
    )
    case = get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found.")
    previous = list_case_feedback(case_id)
    latest_feedback_date = max(
        (item["observed_on"] for item in previous), default=None
    )
    if latest_feedback_date and feedback.observed_on.isoformat() <= latest_feedback_date:
        raise HTTPException(status_code=422, detail="The new observation date must be later than every previous feedback date.")
    report = case.get("report") or {}
    diagnosis = report.get("diagnosis") or {}
    if not diagnosis.get("crop") or not diagnosis.get("disease"):
        raise HTTPException(status_code=409, detail="This case has no usable crop prediction for reassessment.")
    baseline_date = (report.get("observation") or {}).get("observation_date") or str(case.get("created_at", ""))[:10]
    if baseline_date and feedback.observed_on.isoformat() <= baseline_date:
        raise HTTPException(status_code=422, detail="The update date must be later than the original crop report.")
    saved_feedback = save_case_feedback(
        case_id,
        observed_on=feedback.observed_on.isoformat(),
        reported_trend=feedback.reported_trend,
        notes=feedback.notes,
    )
    follow_up = {
        "observed_on": feedback.observed_on.isoformat(),
        "reported_trend": feedback.reported_trend,
        "notes": feedback.notes,
    }
    monitored = monitoring_agent({
        "diagnosis": diagnosis,
        "observation_date": report.get("observation", {}).get("observation_date"),
        "follow_up": follow_up,
    })
    report["follow_up"] = {
        **follow_up,
        "source": "farmer_reported",
        "interpretation": "Farmer-reported observation; not an automated image comparison.",
    }
    report["monitoring"] = {
        "status": monitored.get("monitoring_status", monitored.get("status")),
        "messages": monitored.get("messages", []),
    }
    if monitored.get("monitoring_status") == "reassessment_required":
        reasoning = reasoning_agent({"diagnosis": diagnosis})
        treatment = treatment_agent({
            "diagnosis": diagnosis,
            "evidence_status": reasoning.get("evidence_status"),
            "retrieved_evidence": reasoning.get("retrieved_evidence", []),
        })
        report["reasoning"] = reasoning.get("reasoning_summary")
        from crop_disease.services.reporting import build_case_report
        safe_report = build_case_report({
            "diagnosis": diagnosis,
            "reasoning_summary": reasoning.get("reasoning_summary"),
            "retrieved_evidence": reasoning.get("retrieved_evidence", []),
            "treatment_plan": treatment.get("treatment_plan"),
        })
        report["evidence"] = safe_report["evidence"]
        report["treatment"] = safe_report["treatment"]
        report["feedback_reassessment"] = {
            "reasoning_status": reasoning.get("status"),
            "treatment_status": treatment.get("treatment_status", treatment.get("status")),
            "message": "Worsening or uncertain feedback triggered one bounded evidence and treatment-safety recheck. Expert review is still required.",
        }
    report.setdefault("feedback_history", []).append(saved_feedback)
    final_status = monitored.get("status", "follow_up_recorded")
    update_case_report(case_id, report, final_status)
    return {
        "case_id": case_id,
        "feedback": saved_feedback,
        "monitoring": report["monitoring"],
        "feedback_reassessment": report.get("feedback_reassessment"),
        "feedback_history": list_case_feedback(case_id),
    }


@app.get("/cases/{case_id}", tags=["history"])
def diagnosis_case(case_id: str):
    case = get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found.")
    return case
