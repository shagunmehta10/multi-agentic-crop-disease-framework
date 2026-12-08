"""Shared state passed between all crop-health agents and feedback cycles."""
from typing import Any, TypedDict


class CropWorkflowState(TypedDict, total=False):
    image_path: str
    dataset_source: str
    dataset_record_id: str
    sequence_id: str
    crop_name: str
    growth_stage: str
    location: str
    latitude: float
    longitude: float
    observation_date: str
    observed_at: str
    timezone: str
    image_quality: dict[str, Any]
    diagnosis: dict[str, Any]
    retrieved_evidence: list[dict[str, Any]]
    evidence_status: str
    reasoning_summary: dict[str, Any]
    treatment_plan: dict[str, Any]
    treatment_history: list[dict[str, Any]]
    disease_history: list[dict[str, Any]]
    follow_up: dict[str, Any]
    feedback_retry_count: int
    status: str
    treatment_status: str
    monitoring_status: str
    messages: list[str]
    case_report: dict[str, Any]
