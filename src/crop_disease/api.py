"""FastAPI endpoints for automated dataset-driven multi-agent crop intelligence."""
import json
import os
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
import mimetypes
from fastapi.middleware.cors import CORSMiddleware

from crop_disease import __version__
from crop_disease.services.database import (
    count_cases, database_backend, database_is_connected, get_case, get_case_image,
    save_case_image, list_cases, list_processed_dataset_sources, update_case_report,
)
from crop_disease.services.runtime_memory import memory_status
from crop_disease.services.image_dataset_bootstrap import bootstrap_plantvillage_test_sample
from crop_disease.services.dataset_catalog import inspect_dataset_directory, analyse_datasets
from crop_disease.workflow import DEFAULT_IMAGE_DATASET_DIR, discover_dataset_images, run_dataset_vision_batch
from crop_disease.agents.vision import _load_class_names, _model_paths, _onnx_model_path

_WORKFLOW_LOCK = Lock()
_IMAGE_RESTORE_LOCK = Lock()

app = FastAPI(
    title="AgroMultiAgent",
    description="Automated crop-disease analysis using dataset images, evidence retrieval and treatment safety.",
    version=__version__,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://agromultiagent.vercel.app", "https://aagromind.netlify.app"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Accept", "Content-Type"],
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
            "readiness": "GET /workflow/status",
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
    """Report actual runtime readiness without failing when storage is unavailable."""
    catalog = inspect_dataset_directory()
    images = discover_dataset_images()

    database_connected = database_is_connected()
    processed_count = None
    if database_connected:
        try:
            processed_sources = list_processed_dataset_sources()
            processed_count = sum(
                os.path.normcase(os.path.abspath(str(path))) in processed_sources
                for path in images
            )
        except Exception:
            # Keep the status endpoint useful during a database outage.
            database_connected = False
            processed_count = None

    model_path, class_path = _model_paths()
    onnx_path = _onnx_model_path()
    model_runtime = (
        "onnx" if onnx_path.is_file() and onnx_path.stat().st_size > 0
        else "keras" if model_path.is_file() and model_path.stat().st_size > 0
        else None
    )
    class_names_valid = False
    class_names_count = 0
    if class_path.is_file() and class_path.stat().st_size > 0:
        try:
            class_names = _load_class_names(class_path)
            class_names_count = len(class_names)
            class_names_valid = True
        except (OSError, ValueError, json.JSONDecodeError):
            class_names_valid = False
    model_ready = bool(model_runtime and class_names_valid)
    dataset_image_status = (
        "ready" if images and model_ready
        else "blocked_model_artifacts" if not model_ready
        else "pending_bootstrap"
    )
    workflow_blockers = []
    if not model_ready:
        workflow_blockers.append("Model files or class-name mapping are missing or invalid.")
    if not images:
        workflow_blockers.append("No approved PlantVillage smoke-test images are installed yet.")
    if not database_connected:
        workflow_blockers.append("Case-history database is unavailable; reports cannot be safely persisted.")

    return {
        "mode": "automated_dataset_multi_agent",
        "image_upload_required": False,
        "data_context_mode": "approved_local_datasets_only",
        "external_weather_api": False,
        "weather_provider": None,
        "dataset_directory": catalog["directory"],
        "dataset_files": catalog["total_files"],
        "dataset_catalog_files": catalog["total_files"],
        "dataset_catalog_status": (
            "available_with_files" if catalog.get("total_files", 0) > 0
            else "empty" if catalog.get("available")
            else "missing"
        ),
        "dataset_catalog_note": (
            "CSV/JSON catalogue is descriptive only; PlantVillage image bootstrap is handled separately."
        ),
        "dataset_image_directory": str(DEFAULT_IMAGE_DATASET_DIR),
        "dataset_images_available": len(images),
        "dataset_image_status": dataset_image_status,
        "dataset_image_bootstrap": (
            "available" if images
            else "automatic_on_workflow_run" if model_ready
            else "blocked_missing_model_artifacts"
        ),
        "dataset_new_images_available": (
            max(0, len(images) - processed_count) if processed_count is not None else None
        ),
        "dataset_processed_images": processed_count,
        "model_artifacts": {
            "ready": model_ready,
            "runtime": model_runtime,
            "class_names_available": class_names_valid,
            "class_count": class_names_count,
            "status": "ready" if model_ready else "pending_or_invalid",
            "verification_scope": "non_empty_files_and_valid_class_mapping_only; inference_not_yet_executed",
        },
        "workflow_ready": bool(images and model_ready and database_connected),
        "workflow_blockers": workflow_blockers,
        "database_status": {
            "connected": database_connected,
            "backend": database_backend(),
            "durable_across_service_restarts": database_backend() == "postgresql",
        },
        "agents": ["vision", "reasoning", "treatment"],
        "shared_context": True,
        "monitoring_mode": "deferred",
        "monitoring_deferred": True,
        "monitoring_agent_active": False,
        "manual_farmer_update_required": False,
        "evidence_metrics": _evidence_metrics(),
    }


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
        database_connected = database_is_connected()
        try:
            payload["case_history"] = list_cases(100, 0) if database_connected else []
        except Exception:
            database_connected = False
            payload["case_history"] = []
        backend = database_backend()
        payload["database_status"] = {
            "connected": database_connected,
            "backend": backend,
            "durable_across_service_restarts": backend == "postgresql",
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
    return {"items": items[:limit], "limit": limit, "offset": offset, "has_more": has_more, "total": count_cases()}


@app.post("/cases/{case_id}/feedback", tags=["history"])
def submit_case_feedback(case_id: str):
    raise HTTPException(
        status_code=410,
        detail="Manual farmer updates are disabled in this phase. Automated monitoring is deferred.",
    )

@app.get("/cases/{case_id}/image", tags=["history"])
def diagnosis_case_image(case_id: str):
    """Serve report images from durable database storage, not Render's local disk."""
    from fastapi.responses import Response

    case = get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found.")

    stored_image = get_case_image(case_id)
    if stored_image:
        image_bytes, media_type = stored_image
        return Response(content=image_bytes, media_type=media_type,
                        headers={"Content-Disposition": "inline"})

    # Recover legacy reports once, then persist the bytes in the database.
    report = case.get("report") or {}
    context = report.get("context") if isinstance(report, dict) else {}
    source = context.get("dataset_source") if isinstance(context, dict) else None
    if not isinstance(source, str) or not source.strip():
        raise HTTPException(status_code=404, detail="No sample image is linked to this report.")
    try:
        dataset_root = DEFAULT_IMAGE_DATASET_DIR.resolve()
        image_path = Path(source).resolve()
        try:
            relative_path = image_path.relative_to(dataset_root)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="The sample image is outside the approved dataset.") from exc
        if len(relative_path.parts) != 2 or "___" not in relative_path.parts[0]:
            raise HTTPException(status_code=404, detail="The sample image is not in the approved dataset.")

        allowed_paths = {Path(path).resolve(strict=True) for path in discover_dataset_images()}
        if image_path not in allowed_paths:
            with _IMAGE_RESTORE_LOCK:
                allowed_paths = {Path(path).resolve(strict=True) for path in discover_dataset_images()}
                if image_path not in allowed_paths:
                    _, class_path = _model_paths()
                    if not class_path.is_file():
                        raise RuntimeError("Model class mapping is unavailable.")
                    class_names = _load_class_names(class_path)
                    bootstrap_plantvillage_test_sample(DEFAULT_IMAGE_DATASET_DIR, class_names, limit=25)
                    allowed_paths = {Path(path).resolve(strict=True) for path in discover_dataset_images()}
        image_path = image_path.resolve(strict=True)
        image_path.relative_to(dataset_root)
        if image_path not in allowed_paths:
            raise FileNotFoundError("Referenced image was not restored.")
        image_bytes = image_path.read_bytes()
        media_type = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
        save_case_image(case_id, image_bytes, media_type)
        return Response(content=image_bytes, media_type=media_type,
                        headers={"Content-Disposition": "inline"})
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail="The report image could not be recovered and saved to durable storage.",
        ) from exc


def _refresh_case_severity_if_missing(case: dict) -> dict:
    """Recalculate missing experimental severity from the durable report image."""
    report = case.get("report")
    if not isinstance(report, dict):
        return case
    diagnosis = report.get("diagnosis")
    if not isinstance(diagnosis, dict):
        return case
    current = diagnosis.get("severity_assessment")
    if isinstance(current, dict) and current.get("level") not in {None, "", "unknown"}:
        return case

    from crop_disease.agents.vision import _estimate_experimental_severity

    try:
        # Prefer the image persisted in the database; Render local files are ephemeral.
        stored_image = get_case_image(case["id"])
        if stored_image:
            image_bytes, _media_type = stored_image
            severity = _estimate_experimental_severity(image_bytes)
        else:
            context = report.get("context")
            source = context.get("dataset_source") if isinstance(context, dict) else None
            if not isinstance(source, str) or not source.strip():
                return case
            dataset_root = DEFAULT_IMAGE_DATASET_DIR.resolve()
            image_path = Path(source).resolve(strict=True)
            image_path.relative_to(dataset_root)
            allowed_paths = {Path(path).resolve(strict=True) for path in discover_dataset_images()}
            if image_path not in allowed_paths:
                return case
            severity = _estimate_experimental_severity(str(image_path))

        # Persist the result, including an explicit failure reason, for this old report.
        diagnosis["severity_assessment"] = severity
        update_case_report(case["id"], report, case.get("status", "diagnosis_generated"))
        case["report"] = report
    except Exception:
        # An unavailable legacy image must not break report retrieval.
        return case
    return case

@app.get("/cases/{case_id}", tags=["history"])
def diagnosis_case(case_id: str):
    case = get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found.")
    return _refresh_case_severity_if_missing(case)
