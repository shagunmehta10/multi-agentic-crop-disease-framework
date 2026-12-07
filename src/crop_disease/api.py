"""FastAPI entry point for the crop-disease research prototype."""
from datetime import date, datetime, timezone as dt_timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
import io
import warnings

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from crop_disease.agents.monitoring import monitoring_agent
from crop_disease.services.progression import compare_aligned_leaf_masks
from crop_disease.services.image_quality import analyze_leaf_image
from crop_disease import __version__
from crop_disease.agents.vision import _model_paths, _onnx_model_path
from crop_disease.services.weather import fetch_daily_weather
from crop_disease.services.database import get_case, list_cases, save_case, save_case_observation, list_case_observations, get_observation_image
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
MAX_IMAGE_PIXELS = 25_000_000
FORMAT_BY_SUFFIX = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".webp": "WEBP"}
MIME_BY_SUFFIX = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


def _validate_image_bytes(content: bytes, filename: str, content_type: str) -> tuple[int, int]:
    """Validate declared and decoded format and enforce a decoded-pixel limit."""
    suffix = Path(filename or "").suffix.lower()
    mime = (content_type or "").lower()
    if suffix not in ALLOWED_SUFFIXES or mime not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Upload a JPG, PNG, or WebP image.")
    if mime != MIME_BY_SUFFIX[suffix]:
        raise HTTPException(status_code=415, detail="Declared content type does not match the file extension.")
    from PIL import Image, UnidentifiedImageError
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(content)) as candidate:
                if candidate.format != FORMAT_BY_SUFFIX[suffix]:
                    raise HTTPException(status_code=415, detail="File extension does not match the actual image format.")
                if candidate.width * candidate.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(status_code=413, detail="Image dimensions exceed the 25-megapixel safety limit.")
                dimensions = (candidate.width, candidate.height)
                candidate.verify()
                return dimensions
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid safe image.") from exc


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok", "service": "crop-disease-api", "version": __version__}


@app.get("/workflow/status", tags=["workflow"])
def workflow_status():
    model_path, class_path = _model_paths()
    onnx_path = _onnx_model_path()
    configured = (onnx_path.is_file() or model_path.is_file()) and class_path.is_file()
    return {
        "agents": ["vision", "reasoning", "treatment", "monitoring"],
        "orchestrator": "LangGraph",
        "vision_model": "configured" if configured else "not_configured",
        "vision_runtime": "onnxruntime" if onnx_path.is_file() else ("tensorflow" if model_path.is_file() else "unavailable"),
        "recommendations_enabled": False,
    }


@app.get("/cases", tags=["history"])
def diagnosis_history(limit: int = Query(default=50, ge=1, le=100)):
    """List recent persisted diagnosis cases."""
    return {"items": list_cases(limit)}


@app.get("/cases/{case_id}", tags=["history"])
def diagnosis_case(case_id: str):
    """Return one persisted diagnosis case and its structured report."""
    case = get_case(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Diagnosis case not found.")
    return case


@app.post("/diagnose", tags=["diagnosis"])
async def diagnose_leaf(
    image: UploadFile = File(...),
    crop_name: str | None = Form(default=None),
    growth_stage: str | None = Form(default=None),
    location: str | None = Form(default=None),
    observation_date: date | None = Form(default=None),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    altitude: float | None = Form(default=None),
    location_accuracy_m: float | None = Form(default=None),
    observed_at: str | None = Form(default=None),
    timezone_name: str | None = Form(default=None, alias="timezone"),
    retain_images: bool = Form(default=False),
):
    """Run a leaf image through the workflow; no advice is generated without evidence."""
    if (latitude is None) != (longitude is None):
        raise HTTPException(status_code=422, detail="Provide both latitude and longitude together.")
    if latitude is not None and not -90 <= latitude <= 90:
        raise HTTPException(status_code=422, detail="latitude must be between -90 and 90.")
    if longitude is not None and not -180 <= longitude <= 180:
        raise HTTPException(status_code=422, detail="longitude must be between -180 and 180.")
    if altitude is not None and not -12000 <= altitude <= 100000:
        raise HTTPException(status_code=422, detail="altitude is outside the supported range.")
    if location_accuracy_m is not None and not 0 <= location_accuracy_m <= 100000:
        raise HTTPException(status_code=422, detail="location accuracy must be non-negative.")
    captured_at = datetime.now(dt_timezone.utc)
    if observed_at:
        try:
            captured_at = datetime.fromisoformat(observed_at.replace("Z", "+00:00"))
            if captured_at.tzinfo is None:
                raise ValueError("timezone offset required")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="observed_at must be an ISO-8601 timestamp with timezone offset.") from exc
    effective_date = observation_date or captured_at.date()

    content = await image.read(MAX_IMAGE_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")

    suffix = Path(image.filename or "").suffix.lower()
    _validate_image_bytes(content, image.filename or "", image.content_type or "")
    image_quality = analyze_leaf_image(content)

    temporary_path: str | None = None
    try:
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
            "observation_date": effective_date.isoformat(),
            "observed_at": captured_at.isoformat(),
            "timezone": timezone_name,
            "altitude": altitude,
            "location_accuracy_m": location_accuracy_m,
            "image_quality": image_quality,
            "messages": [],
        })
        report = result.get("case_report", result)
        predicted_crop = (result.get("diagnosis") or {}).get("crop")
        saved = save_case(report, crop=crop_name or predicted_crop, location=location or (f"{latitude:.5f}, {longitude:.5f}" if latitude is not None and longitude is not None else None))
        baseline = None
        if retain_images:
            baseline = save_case_observation(
                saved["id"], image_bytes=content, image_quality=image_quality,
                observation_type="baseline", observed_at=captured_at,
                timezone_name=timezone_name, latitude=latitude, longitude=longitude,
            )
        return {**result, "case_id": saved["id"], "case_created_at": saved["created_at"],
                "image_retention_enabled": bool(retain_images),
                "baseline_observation_id": baseline["id"] if baseline else None}
    finally:
        if temporary_path:
            Path(temporary_path).unlink(missing_ok=True)
        await image.close()



@app.get("/cases/{case_id}/observations", tags=["monitoring"])
def case_observations(case_id: str):
    if get_case(case_id) is None:
        raise HTTPException(status_code=404, detail="Diagnosis case not found.")
    return {"items": list_case_observations(case_id)}


@app.post("/cases/{case_id}/follow-up", tags=["monitoring"])
async def upload_case_follow_up(
    case_id: str,
    image: UploadFile = File(...),
    observed_at: str | None = Form(default=None),
    timezone_name: str | None = Form(default=None, alias="timezone"),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    retain_images: bool = Form(default=False),
):
    if get_case(case_id) is None:
        raise HTTPException(status_code=404, detail="Diagnosis case not found.")
    if not retain_images:
        raise HTTPException(status_code=400, detail="Image retention consent is required.")
    observations = list_case_observations(case_id)
    baseline = next((item for item in observations if item["observation_type"] == "baseline"), None)
    if baseline is None:
        raise HTTPException(status_code=409, detail="No retained baseline image exists for this case.")
    if (latitude is None) != (longitude is None):
        raise HTTPException(status_code=422, detail="Provide both latitude and longitude together.")
    captured_at = datetime.now(dt_timezone.utc)
    if observed_at:
        try:
            captured_at = datetime.fromisoformat(observed_at.replace("Z", "+00:00"))
            if captured_at.tzinfo is None:
                raise ValueError("timezone offset required")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="observed_at must include a timezone offset.") from exc
    content = await image.read(MAX_IMAGE_BYTES + 1)
    try:
        if not content:
            raise HTTPException(status_code=400, detail="The uploaded image is empty.")
        if len(content) > MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")
        _validate_image_bytes(content, image.filename or "", image.content_type or "")
        quality = analyze_leaf_image(content)
        baseline_data = get_observation_image(case_id, baseline["id"])
        if baseline_data is None:
            raise HTTPException(status_code=409, detail="The retained baseline image is unavailable.")
        observation = save_case_observation(
            case_id, image_bytes=content, image_quality=quality,
            observation_type="follow_up", observed_at=captured_at,
            timezone_name=timezone_name, latitude=latitude, longitude=longitude,
        )
        return {
            "observation": observation,
            "comparison": {"status": "stored_pending_visual_review",
                           "baseline_observation_id": baseline["id"],
                           "follow_up_observation_id": observation["id"]},
            "interpretation": "Both dated images are saved. Automated visual comparison is not yet validated and this result does not establish disease progression or severity.",
        }
    finally:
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
            _validate_image_bytes(data, upload.filename or "", upload.content_type or "")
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


# Serve the lightweight web dashboard and its local assets from the same API.
WEB_DIR = Path(__file__).resolve().parents[2] / "web"
if WEB_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")


@app.get("/", include_in_schema=False)
def web_dashboard():
    index_file = WEB_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="Web dashboard files are not installed.")
    return FileResponse(index_file)


# Serve static frontend files at the root paths used by Vercel as well.
if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web-root")
