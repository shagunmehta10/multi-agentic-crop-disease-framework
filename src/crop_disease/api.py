"""FastAPI endpoints for automated, dataset-driven crop disease analysis."""
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import json

from crop_disease import __version__
from crop_disease.services.database import get_case, list_cases
from crop_disease.services.dataset_catalog import inspect_dataset_directory, analyse_datasets
from crop_disease.workflow import dataset_workflow

app = FastAPI(
    title="AgroMultiAgent",
    description="Automated crop-disease dataset discovery, analysis and evidence review.",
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


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok", "service": "agromultiagent-api", "mode": "automated_dataset_analysis"}


@app.get("/workflow/status", tags=["workflow"])
def workflow_status():
    catalog = inspect_dataset_directory()
    return {
        "mode": "automated_dataset_analysis",
        "image_upload_required": False,
        "external_weather_api": False,
        "dataset_directory": catalog["directory"],
        "dataset_files": catalog["total_files"],
        "agents": ["dataset_ingestion", "disease_analysis", "reasoning", "treatment", "monitoring"],
        "recommendations_enabled": False,
    }


@app.get("/datasets", tags=["datasets"])
def dataset_catalog():
    return inspect_dataset_directory()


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
def workflow_run():
    result = dataset_workflow.invoke({"messages": []})
    analysis = result.get("analysis", {})
    return {
        **analysis,
        "workflow_status": result.get("status"),
        "reasoning": result.get("reasoning"),
        "treatment": result.get("treatment"),
        "monitoring": result.get("monitoring"),
        "messages": result.get("messages", []),
    }


@app.get("/cases", tags=["history"])
def diagnosis_history(limit: int = Query(default=50, ge=1, le=100)):
    return {"items": list_cases(limit)}


@app.get("/cases/{case_id}", tags=["history"])
def diagnosis_case(case_id: str):
    case = get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found.")
    return case
