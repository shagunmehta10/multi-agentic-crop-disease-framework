"""FastAPI endpoints for automated dataset-driven multi-agent crop intelligence."""
import json
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from crop_disease import __version__
from crop_disease.services.database import get_case, list_cases
from crop_disease.services.runtime_memory import memory_status
from crop_disease.services.dataset_catalog import inspect_dataset_directory, analyse_datasets
from crop_disease.workflow import DEFAULT_IMAGE_DATASET_DIR, discover_dataset_images, run_dataset_vision_batch

_WORKFLOW_LOCK = Lock()

app = FastAPI(
    title="AgroMultiAgent",
    description="Automated crop-disease analysis using dataset images, four agents and evidence retrieval.",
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
            "run_four_agents": "POST /workflow/run",
            "case_history": "GET /cases",
        },
    }


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok", "service": "agromultiagent-api", "mode": "automated_dataset_multi_agent"}


@app.get("/system/memory", tags=["system"])
def system_memory():
    """Free, local process/container memory telemetry (psutil + cgroups)."""
    return {"status": "ok", "memory": memory_status(), "monitoring": "psutil_open_source_no_paid_service"}


@app.get("/workflow/status", tags=["workflow"])
def workflow_status():
    catalog = inspect_dataset_directory()
    images = discover_dataset_images()
    return {
        "mode": "automated_dataset_multi_agent",
        "image_upload_required": False,
        "external_weather_api": False,
        "dataset_directory": catalog["directory"],
        "dataset_files": catalog["total_files"],
        "dataset_image_directory": str(DEFAULT_IMAGE_DATASET_DIR),
        "dataset_images_available": len(images),
        "agents": ["vision", "reasoning", "treatment", "monitoring"],
        "shared_context": True,
        "bounded_feedback": True,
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
def workflow_run(limit: int = Query(default=25, ge=1, le=100)):
    # Prevent overlapping model runs from multiplying ONNX/model memory.
    if not _WORKFLOW_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="A dataset analysis is already running. Wait for it to finish.")
    try:
        payload = run_dataset_vision_batch(limit=limit)
        payload["case_history"] = list_cases(limit)
        payload["database_status"] = {
            "connected": True,
            "saved_cases_returned": len(payload["case_history"]),
        }
        payload["memory_status"] = memory_status()
        return payload
    finally:
        _WORKFLOW_LOCK.release()


@app.get("/cases", tags=["history"])
def diagnosis_history(limit: int = Query(default=50, ge=1, le=100)):
    return {"items": list_cases(limit)}


@app.get("/cases/{case_id}", tags=["history"])
def diagnosis_case(case_id: str):
    case = get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found.")
    return case
