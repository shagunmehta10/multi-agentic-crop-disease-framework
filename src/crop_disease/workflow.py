"""LangGraph orchestration for the four crop-health agents.

Dataset mode selects images already stored in the configured dataset directory.
No browser upload endpoint is needed. A bounded Monitoring -> Reasoning ->
Treatment feedback route is available when a dated follow-up reports worsening.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from crop_disease.agents import monitoring_agent, reasoning_agent, treatment_agent, vision_agent
from crop_disease.services.reporting import reporting_agent
from crop_disease.services.database import save_case
from crop_disease.state import CropWorkflowState

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_IMAGE_DATASET_DIR = Path(os.getenv("CROP_DISEASE_IMAGE_DATASET_DIR", "data/image_datasets"))
MAX_DATASET_IMAGES_PER_RUN = int(os.getenv("CROP_DISEASE_MAX_IMAGES_PER_RUN", "100"))


def _after_vision(state: CropWorkflowState) -> str:
    return "reasoning" if state.get("diagnosis") else "report"


def _after_reasoning(state: CropWorkflowState) -> str:
    # Always invoke the Treatment Agent after a usable prediction. It owns the
    # independent authorization gate and must explicitly record blocked cases.
    return "treatment"


def _after_treatment(state: CropWorkflowState) -> str:
    # Monitoring is independent of treatment authorization: record the need
    # for a dated follow-up even when treatment is blocked.
    return "monitoring"


def _after_monitoring(state: CropWorkflowState) -> str:
    follow_up = state.get("follow_up") or {}
    retry_count = int(state.get("feedback_retry_count", 0))
    if follow_up.get("reported_trend") == "worsening" and retry_count < 1:
        return "reasoning"
    return "report"


def _prepare_feedback(state: CropWorkflowState) -> CropWorkflowState:
    return {
        "feedback_retry_count": int(state.get("feedback_retry_count", 0)) + 1,
        "messages": ["Monitoring reported worsening; bounded re-evaluation has been triggered using the updated shared case context."],
    }


def build_workflow():
    graph = StateGraph(CropWorkflowState)
    graph.add_node("vision", vision_agent)
    graph.add_node("reasoning", reasoning_agent)
    graph.add_node("treatment", treatment_agent)
    graph.add_node("monitoring", monitoring_agent)
    graph.add_node("feedback", _prepare_feedback)
    graph.add_node("report", reporting_agent)
    graph.add_edge(START, "vision")
    graph.add_conditional_edges("vision", _after_vision, {"reasoning": "reasoning", "report": "report"})
    graph.add_conditional_edges("reasoning", _after_reasoning, {"treatment": "treatment", "report": "report"})
    graph.add_conditional_edges("treatment", _after_treatment, {"monitoring": "monitoring", "report": "report"})
    graph.add_conditional_edges("monitoring", _after_monitoring, {"reasoning": "feedback", "report": "report"})
    graph.add_edge("feedback", "reasoning")
    graph.add_edge("report", END)
    return graph.compile()


workflow = build_workflow()


def discover_dataset_images(root: str | Path | None = None, limit: int = MAX_DATASET_IMAGES_PER_RUN) -> list[Path]:
    """Discover images already present in a dataset folder; never accept uploads."""
    directory = Path(root) if root else DEFAULT_IMAGE_DATASET_DIR
    if limit < 1:
        raise ValueError("limit must be positive")
    if not directory.exists():
        return []
    return sorted(
        (path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: str(path).casefold(),
    )[:limit]


def run_dataset_vision_batch(root: str | Path | None = None, limit: int = MAX_DATASET_IMAGES_PER_RUN) -> dict[str, Any]:
    """Run all four agents on existing dataset images and persist traceable case reports."""
    images = discover_dataset_images(root, limit)
    outcomes = []
    for image_path in images:
        result = workflow.invoke({
            "image_path": str(image_path),
            "messages": [],
            "dataset_source": str(image_path),
            "observation_date": None,
        })
        report = result.get("case_report") or {}
        diagnosis = result.get("diagnosis") or {}
        case = save_case(report, crop=diagnosis.get("crop"), location=None)
        outcomes.append({
            "case_id": case["id"],
            "dataset_image": str(image_path),
            "status": result.get("status", "unknown"),
            "diagnosis": diagnosis or None,
            "evidence_status": result.get("evidence_status", "not_evaluated"),
            "treatment_status": result.get("treatment_status", "not_reached"),
            "monitoring_status": result.get("monitoring_status", "not_reached"),
            "feedback_retry_count": result.get("feedback_retry_count", 0),
            "messages": result.get("messages", []),
        })
    return {
        "status": "completed" if outcomes else "no_images_found",
        "dataset_directory": str(Path(root) if root else DEFAULT_IMAGE_DATASET_DIR),
        "images_processed": len(outcomes),
        "limit": limit,
        "results": outcomes,
        "limitations": [
            "The current MobileNetV2 model was trained on PlantVillage and is not validated for every crop or field condition.",
            "Model softmax scores are uncalibrated and are not disease probabilities.",
            "Severity segmentation is not implemented by this classifier.",
            "Monitoring feedback requires a dated follow-up observation for the same case; batch processing alone cannot infer treatment response.",
            "Treatment remains blocked unless exact crop-disease evidence passes the independent safety gate.",
        ],
    }
