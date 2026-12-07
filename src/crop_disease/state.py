"""Shared state passed between LangGraph agent nodes."""
from typing import Any, TypedDict


class CropWorkflowState(TypedDict, total=False):
    image_path: str
    crop_name: str
    growth_stage: str
    location: str
    latitude: float
    longitude: float
    observation_date: str
    observed_at: str
    timezone: str
    altitude: float
    location_accuracy_m: float
    image_quality: dict[str, Any]
    diagnosis: dict[str, Any]
    weather_context: dict[str, Any]
    retrieved_evidence: list[dict[str, Any]]
    evidence_status: str
    reasoning_summary: dict[str, Any]
    treatment_plan: dict[str, Any]
    follow_up: dict[str, Any]
    status: str
    messages: list[str]
    case_report: dict[str, Any]
