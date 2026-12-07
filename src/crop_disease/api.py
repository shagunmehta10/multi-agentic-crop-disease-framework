"""FastAPI entry point."""
from datetime import date
import httpx
from fastapi import FastAPI, HTTPException, Query
from crop_disease import __version__
from crop_disease.services.weather import fetch_daily_weather
from crop_disease.workflow import workflow

app = FastAPI(title="Multi-Agentic Crop Disease Framework", description="Research prototype for crop disease detection and decision support.", version=__version__)


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok", "service": "crop-disease-api", "version": __version__}


@app.get("/workflow/status", tags=["workflow"])
def workflow_status():
    return {"agents": ["vision", "reasoning", "treatment", "monitoring"], "orchestrator": "LangGraph", "vision_model": "not_configured", "recommendations_enabled": False}


@app.post("/workflow/demo", tags=["workflow"])
def workflow_demo():
    """Exercise the safe workflow boundary without pretending a model exists."""
    return workflow.invoke({"status": "started", "messages": []})


@app.get("/weather/daily", tags=["environment"])
async def daily_weather(latitude: float = Query(..., ge=-90, le=90), longitude: float = Query(..., ge=-180, le=180), start_date: date = Query(...), end_date: date = Query(...)):
    """Fetch NASA POWER context for caller-supplied coordinates and dates."""
    if start_date > end_date:
        raise HTTPException(status_code=422, detail="start_date must be on or before end_date")
    try:
        return await fetch_daily_weather(latitude, longitude, start_date, end_date)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="NASA POWER request failed") from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
