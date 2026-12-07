"""FastAPI entry point."""

from fastapi import FastAPI

from crop_disease import __version__
from crop_disease.workflow import workflow

app = FastAPI(
    title="Multi-Agentic Crop Disease Framework",
    description="Research prototype for crop disease detection and decision support.",
    version=__version__,
)


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok", "service": "crop-disease-api", "version": __version__}


@app.get("/workflow/status", tags=["workflow"])
def workflow_status():
    return {
        "agents": ["vision", "reasoning", "treatment", "monitoring"],
        "orchestrator": "LangGraph",
        "vision_model": "not_configured",
        "recommendations_enabled": False,
    }


@app.post("/workflow/demo", tags=["workflow"])
def workflow_demo():
    """Exercise the safe workflow boundary without pretending a model exists."""
    return workflow.invoke({"status": "started", "messages": []})
