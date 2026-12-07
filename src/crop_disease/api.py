"""FastAPI entry point for the crop-disease research prototype."""
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from crop_disease.agents.monitoring import monitoring_agent
from crop_disease.services.progression import compare_aligned_leaf_masks
from crop_disease import __version__
from crop_disease.agents.vision import _model_paths
from crop_disease.services.weather import fetch_daily_weather
from crop_disease.workflow import workflow

app = FastAPI(
    title="Multi-Agentic Crop Disease Framework",
    description="Research prototype for crop disease detection and decision support.",
    version=__version__,
)

class FollowUpRequest(BaseModel):
    observation_date: date
    follow_up_date: date
    reported_trend: str = Field(..., pattern="^(improving|stable|worsening|uncertain)$")
    notes: str | None = Field(default=None, max_length=2000)


MAX_IMAGE_BYTES = 10 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok", "service": "crop-disease-api", "version": __version__}


@app.get("/workflow/status", tags=["workflow"])
def workflow_status():
    model_path, class_path = _model_paths()
    configured = model_path.is_file() and class_path.is_file()
    return {
        "agents": ["vision", "reasoning", "treatment", "monitoring"],
        "orchestrator": "LangGraph",
        "vision_model": "configured" if configured else "not_configured",
        "recommendations_enabled": False,
    }


@app.post("/diagnose", tags=["diagnosis"])
async def diagnose_leaf(
    image: UploadFile = File(...),
    crop_name: str | None = Form(default=None),
    growth_stage: str | None = Form(default=None),
    location: str | None = Form(default=None),
    observation_date: date | None = Form(default=None),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
):
    """Run a leaf image through the workflow; no advice is generated without evidence."""
    if (latitude is None) != (longitude is None):
        raise HTTPException(status_code=422, detail="Provide both latitude and longitude together.")
    if latitude is not None and not -90 <= latitude <= 90:
        raise HTTPException(status_code=422, detail="latitude must be between -90 and 90.")
    if longitude is not None and not -180 <= longitude <= 180:
        raise HTTPException(status_code=422, detail="longitude must be between -180 and 180.")

    content_type = (image.content_type or "").lower()
    suffix = Path(image.filename or "").suffix.lower()
    if content_type not in ALLOWED_CONTENT_TYPES or suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=415, detail="Upload a JPG, PNG, or WebP image.")

    content = await image.read(MAX_IMAGE_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")

    temporary_path: str | None = None
    try:
        # Verify actual image bytes instead of trusting the filename or MIME type.
        from PIL import Image, UnidentifiedImageError
        import io

        try:
            with Image.open(io.BytesIO(content)) as candidate:
                candidate.verify()
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.") from exc

        with NamedTemporaryFile(prefix="crop-leaf-", suffix=suffix, delete=False) as temp:
            temp.write(content)
            temporary_path = temp.name

        result = await workflow.ainvoke({
            "image_path": temporary_path,
            "crop_name": crop_name,
            "growth_stage": growth_stage,
            "location": location,
            "latitude": latitude,
            "longitude": longitude,
            "observation_date": observation_date.isoformat() if observation_date else None,
            "messages": [],
        })
        return result
    finally:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)
        await image.close()


@app.post("/monitor/compare-aligned-masks", tags=["monitoring"])
async def compare_follow_up_masks(
    baseline_image: UploadFile = File(...),
    follow_up_image: UploadFile = File(...),
    baseline_mask: UploadFile = File(...),
    follow_up_mask: UploadFile = File(...),
    baseline_date: date = Form(...),
    follow_up_date: date = Form(...),
    sequence_id: str = Form(..., min_length=1, max_length=200),
    alignment_confirmed: bool = Form(...),
):
    """Measure paired binary symptom masks; this endpoint does not diagnose severity."""
    uploads = [baseline_image, follow_up_image, baseline_mask, follow_up_mask]
    try:
        contents = []
        for upload in uploads:
            data = await upload.read(MAX_IMAGE_BYTES + 1)
            if not data:
                raise HTTPException(status_code=400, detail="All four image and mask uploads must be non-empty.")
            if len(data) > MAX_IMAGE_BYTES:
                raise HTTPException(status_code=413, detail="Each image or mask must be 10 MB or smaller.")
            contents.append(data)
        try:
            return compare_aligned_leaf_masks(
                baseline_image=contents[0], follow_up_image=contents[1],
                baseline_mask=contents[2], follow_up_mask=contents[3],
                baseline_date=baseline_date.isoformat(), follow_up_date=follow_up_date.isoformat(),
                sequence_id=sequence_id, alignment_confirmed=alignment_confirmed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        for upload in uploads:
            await upload.close()


@app.post("/monitor/follow-up", tags=["monitoring"])
def record_follow_up(payload: FollowUpRequest):
    """Validate a user-reported follow-up trend; this does not compare images."""
    result = monitoring_agent({
        "observation_date": payload.observation_date.isoformat(),
        "follow_up": {
            "observed_on": payload.follow_up_date.isoformat(),
            "reported_trend": payload.reported_trend,
            "notes": payload.notes,
        },
    })
    if result.get("status") == "follow_up_invalid":
        raise HTTPException(status_code=422, detail=result["messages"][0])
    return result


@app.post("/workflow/demo", tags=["workflow"])
async def workflow_demo():
    """Exercise the safe workflow boundary without pretending a model exists."""
    return await workflow.ainvoke({"status": "started", "messages": []})


@app.get("/weather/daily", tags=["environment"])
async def daily_weather(
    latitude: float = Query(..., ge=-90, le=90),
    longitude: float = Query(..., ge=-180, le=180),
    start_date: date = Query(...),
    end_date: date = Query(...),
):
    """Fetch NASA POWER context for caller-supplied coordinates and dates."""
    if start_date > end_date:
        raise HTTPException(status_code=422, detail="start_date must be on or before end_date")
    try:
        return await fetch_daily_weather(latitude, longitude, start_date, end_date)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="NASA POWER request failed") from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
