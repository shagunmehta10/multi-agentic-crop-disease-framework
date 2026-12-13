"""LangGraph orchestration through the Treatment Agent.

Dataset mode selects images already stored in the configured dataset directory.
No browser upload endpoint or manual farmer update is required. Monitoring is
intentionally deferred to a later project phase.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from crop_disease.agents import reasoning_agent, treatment_agent, vision_agent
from crop_disease.agents.vision import _download_model_artifacts, _load_class_names, _model_paths
from crop_disease.services.image_dataset_bootstrap import bootstrap_plantvillage_test_sample
from crop_disease.services.reporting import reporting_agent
from crop_disease.services.database import list_processed_dataset_sources, save_case
from crop_disease.services.runtime_memory import memory_budget_exceeded, memory_status
from crop_disease.state import CropWorkflowState

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_IMAGE_DATASET_DIR = Path(os.getenv("CROP_DISEASE_IMAGE_DATASET_DIR", "data/image_datasets"))
MAX_DATASET_IMAGES_PER_RUN = int(os.getenv("CROP_DISEASE_MAX_IMAGES_PER_RUN", "5"))


def _after_vision(state: CropWorkflowState) -> str:
    return "reasoning" if state.get("diagnosis") else "report"


def _after_reasoning(state: CropWorkflowState) -> str:
    # Always invoke the Treatment Agent after a usable prediction. It owns the
    # independent authorization gate and must explicitly record blocked cases.
    return "treatment"


def _mark_monitoring_deferred(state: CropWorkflowState) -> CropWorkflowState:
    """Record the phase boundary without running monitoring logic."""
    return {
        "monitoring_status": "deferred",
        "messages": ["The Monitoring Agent is deferred to a later project phase."],
    }


def build_workflow():
    graph = StateGraph(CropWorkflowState)
    graph.add_node("vision", vision_agent)
    graph.add_node("reasoning", reasoning_agent)
    graph.add_node("treatment", treatment_agent)
    graph.add_node("phase_status", _mark_monitoring_deferred)
    graph.add_node("report", reporting_agent)
    graph.add_edge(START, "vision")
    graph.add_conditional_edges("vision", _after_vision, {"reasoning": "reasoning", "report": "report"})
    graph.add_conditional_edges("reasoning", _after_reasoning, {"treatment": "treatment", "report": "report"})
    graph.add_edge("treatment", "phase_status")
    graph.add_edge("phase_status", "report")
    graph.add_edge("report", END)
    return graph.compile()


workflow = build_workflow()


def discover_dataset_images(root: str | Path | None = None, limit: int = 100000) -> list[Path]:
    """Discover only manifest-approved PlantVillage images in the production folder.

    Explicit roots remain available to isolated tests and offline evaluation.
    The production directory requires a provenance manifest produced by the
    approved PlantVillage bootstrapper; loose files are never auto-predicted.
    """
    directory = Path(root) if root is not None else DEFAULT_IMAGE_DATASET_DIR
    if limit < 1:
        raise ValueError("limit must be positive")
    if not directory.exists():
        return []

    approved_paths: set[Path] | None = None
    approved_classes: set[str] | None = None
    if root is None:
        manifest_path = directory / "dataset_manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if (
            not isinstance(manifest, dict)
            or manifest.get("dataset") != "geraldmc/plantvillage-tiny"
            or manifest.get("revision") != "v0.1.0"
            or manifest.get("source_split") != "test metadata field; only held-out rows are selected"
            or manifest.get("use") != "research_prototype_smoke_test_only_not_independent_accuracy_validation"
        ):
            return []
        raw_files = manifest.get("selected_files")
        raw_classes = manifest.get("class_names_matched")
        if not isinstance(raw_files, list) or not raw_files or not isinstance(raw_classes, list):
            return []
        try:
            approved_paths = set()
            for raw_path in raw_files:
                candidate = Path(raw_path).resolve()
                candidate.relative_to(directory.resolve())
                if not candidate.is_file():
                    return []
                approved_paths.add(candidate)
        except (OSError, ValueError, TypeError):
            return []
        approved_classes = {str(item).casefold() for item in raw_classes if isinstance(item, str)}
        if not approved_paths or not approved_classes:
            return []

    # First balance by crop, then by disease/health class within each crop.
    # Every production image must also be explicitly listed in the manifest.
    by_crop: dict[str, dict[str, list[Path]]] = {}
    for path in directory.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        resolved = path.resolve()
        if approved_paths is not None and resolved not in approved_paths:
            continue
        relative = path.relative_to(directory)
        if approved_paths is None:
            # Explicit roots are used for isolated tests and offline research;
            # preserve generic discovery there, but never in production.
            label = relative.parts[0] if len(relative.parts) > 1 else "__unlabelled__"
            crop = label.split("___", 1)[0].casefold() if "___" in label else "__unlabelled__"
        else:
            if len(relative.parts) != 2:
                continue
            label = relative.parts[0]
            if "___" not in label or label.casefold() not in approved_classes:
                continue
            crop = label.split("___", 1)[0].casefold()
        by_crop.setdefault(crop, {}).setdefault(label.casefold(), []).append(path)

    for class_groups in by_crop.values():
        for paths in class_groups.values():
            paths.sort(key=lambda path: str(path).casefold())

    selected: list[Path] = []
    crops = sorted(by_crop)
    while len(selected) < limit:
        added_this_round = False
        for crop in crops:
            if len(selected) >= limit:
                break
            available_classes = [
                label for label in sorted(by_crop[crop]) if by_crop[crop][label]
            ]
            if available_classes:
                label = available_classes[0]
                selected.append(by_crop[crop][label].pop(0))
                added_this_round = True
        if not added_this_round:
            break
    return selected


def run_dataset_vision_batch(root: str | Path | None = None, limit: int = MAX_DATASET_IMAGES_PER_RUN, offset: int = 0) -> dict[str, Any]:
    """Run Vision, Evidence/Reasoning and Treatment agents on approved images.

    If the approved image folder is empty, provision a small labelled PlantVillage
    research sample from Hugging Face. The model must be configured and its class
    names must match; no arbitrary or unlabelled image is introduced.
    """
    requested_limit = limit
    if offset < 0:
        raise ValueError("offset must be zero or greater")
    limit = min(limit, MAX_DATASET_IMAGES_PER_RUN)
    memory_before = memory_status()
    # Refresh only files owned by our prior PlantVillage bootstrap when its
    # manifest records the older class-only sampler. Never touch user images.
    if root is None:
        manifest_path = DEFAULT_IMAGE_DATASET_DIR / "dataset_manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                manifest = {}
            if (
                isinstance(manifest, dict)
                and manifest.get("dataset") == "geraldmc/plantvillage-tiny"
                and manifest.get("sampling") != "crop-round-robin-v2; one per crop family before additional classes within a crop"
            ):
                for generated_image in DEFAULT_IMAGE_DATASET_DIR.rglob("pv_test_*.jpg"):
                    generated_image.unlink(missing_ok=True)
                manifest_path.unlink(missing_ok=True)
    discovered_images = discover_dataset_images(root)
    try:
        processed_sources = list_processed_dataset_sources()
    except Exception:
        return {
            "status": "database_unavailable",
            "dataset_directory": str(DEFAULT_IMAGE_DATASET_DIR if root is None else root),
            "images_processed": 0,
            "limit": limit,
            "offset": offset,
            "total_images_available": len(discovered_images),
            "message": "The case-history database is unavailable. No images were processed because reports could not be safely checked or saved. Restore database connectivity and retry.",
            "results": [],
        }
    indexed_unprocessed = [
        (index, path) for index, path in enumerate(discovered_images)
        if index >= offset
        and os.path.normcase(os.path.abspath(str(path))) not in processed_sources
    ]
    selected_images = indexed_unprocessed[:limit]
    images = [path for _, path in selected_images]
    total_images_available = len(discovered_images)
    bootstrap_result = None
    bootstrap_stage = "model_artifacts"
    if not discovered_images and root is None:
        try:
            _download_model_artifacts()
            bootstrap_stage = "PlantVillage_Hub_sample"
            _, class_path = _model_paths()
            if not class_path.is_file():
                raise FileNotFoundError("Model class_names.json is unavailable; configure CROP_DISEASE_MODEL_BASE_URL.")
            class_names = _load_class_names(class_path)
            bootstrap_result = bootstrap_plantvillage_test_sample(
                DEFAULT_IMAGE_DATASET_DIR, class_names, limit=25
            )
            discovered_images = discover_dataset_images(None)
            processed_sources = list_processed_dataset_sources()
            indexed_unprocessed = [
                (index, path) for index, path in enumerate(discovered_images)
                if index >= offset
                and os.path.normcase(os.path.abspath(str(path))) not in processed_sources
            ]
            selected_images = indexed_unprocessed[:limit]
            images = [path for _, path in selected_images]
            total_images_available = len(discovered_images)
        except Exception as exc:
            # Return actionable diagnostics without exposing configured URLs,
            # query strings, credentials, or signed image-download links.
            from httpx import HTTPStatusError, RequestError

            detail = "Automatic sample provisioning failed."
            if isinstance(exc, FileNotFoundError):
                detail = str(exc)
            elif isinstance(exc, HTTPStatusError):
                detail = f"The {bootstrap_stage} request returned HTTP {exc.response.status_code} after retry attempts."
            elif isinstance(exc, RequestError):
                detail = "A network request to the configured model host or Hugging Face could not be completed."
            elif isinstance(exc, ValueError):
                detail = str(exc)
            return {
                "status": "dataset_bootstrap_failed",
                "dataset_directory": str(DEFAULT_IMAGE_DATASET_DIR),
                "images_processed": 0,
                "limit": limit,
                "offset": offset,
                "total_images_available": total_images_available,
                "bootstrap_stage": bootstrap_stage,
                "bootstrap_error": type(exc).__name__,
                "bootstrap_error_detail": detail,
                "message": "No local dataset images were present and automatic sample provisioning failed. Check the diagnostic detail, model artifacts, and dataset availability.",
                "results": [],
            }
    outcomes = []
    memory_guard_triggered = False
    for image_path in images:
        if memory_budget_exceeded():
            memory_guard_triggered = True
            break
        result = workflow.invoke({
            "image_path": str(image_path),
            "messages": [],
            "dataset_source": str(image_path),
            "observation_date": None,
        })
        report = result.get("case_report") or {}
        diagnosis = result.get("diagnosis") or {}
        case = save_case(
            report, crop=diagnosis.get("crop"), location=None,
            image_bytes=Path(image_path).read_bytes(),
        )
        case_report = result.get("case_report") or {}
        evidence_report = case_report.get("evidence") or {}
        treatment_report = case_report.get("treatment") or {}
        relative_image = Path(image_path).relative_to(
            Path(root) if root else DEFAULT_IMAGE_DATASET_DIR
        )
        dataset_label = relative_image.parts[0] if len(relative_image.parts) > 1 else None
        outcomes.append({
            "case_id": case["id"],
            "dataset_image": str(image_path),
            "dataset_label": dataset_label,
            "status": result.get("status", "unknown"),
            "diagnosis": diagnosis or None,
            "evidence_status": result.get("evidence_status", "not_evaluated"),
            "evidence_sources": evidence_report.get("sources", []),
            "reasoning_summary": case_report.get("reasoning"),
            "treatment_status": result.get("treatment_status", "not_reached"),
            "treatment_reason": treatment_report.get("reason"),
            "monitoring_status": "deferred",
            "feedback_retry_count": result.get("feedback_retry_count", 0),
            "messages": result.get("messages", []),
        })
        del result, report, diagnosis, case
        gc.collect()
    if memory_guard_triggered:
        next_offset = (
            selected_images[len(outcomes) - 1][0] + 1
            if outcomes else offset
        )
    elif len(selected_images) < limit:
        next_offset = len(discovered_images)
    elif selected_images:
        next_offset = selected_images[-1][0] + 1
    else:
        next_offset = len(discovered_images)
    processed_this_batch = {
        os.path.normcase(os.path.abspath(str(outcome["dataset_image"])))
        for outcome in outcomes
    }
    has_more = any(
        index >= next_offset
        and os.path.normcase(os.path.abspath(str(path))) not in processed_sources
        and os.path.normcase(os.path.abspath(str(path))) not in processed_this_batch
        for index, path in enumerate(discovered_images)
    )

    class_coverage: dict[str, int] = {}
    for outcome in outcomes:
        label = outcome.get("dataset_label")
        if label:
            class_coverage[label] = class_coverage.get(label, 0) + 1

    processed_available = sum(
        os.path.normcase(os.path.abspath(str(path))) in processed_sources
        for path in discovered_images
    )
    no_new_images = bool(discovered_images) and processed_available == len(discovered_images)
    return {
        "status": (
            "memory_guard_stopped" if memory_guard_triggered
            else "completed" if outcomes
            else "already_processed" if no_new_images
            else "no_images_found"
        ),
        "message": (
            "All images in the approved folder already have saved reports. No duplicate reports were created."
            if no_new_images else
            "No image files were found in the approved folder."
            if not discovered_images else
            "The dataset batch finished."
        ),
        "dataset_directory": str(Path(root) if root else DEFAULT_IMAGE_DATASET_DIR),
        "images_processed": len(outcomes),
        "new_images_available": max(0, len(discovered_images) - processed_available),
        "processed_images_available": processed_available,
        "dataset_class_count": len(class_coverage),
        "dataset_class_coverage": class_coverage,
        "limit": limit,
        "requested_limit": requested_limit,
        "offset": offset,
        "next_offset": next_offset,
        "total_images_available": total_images_available,
        "has_more": has_more,
        "memory_guard_triggered": memory_guard_triggered,
        "memory_before": memory_before,
        "memory_after": memory_status(),
        "results": outcomes,
        "dataset_bootstrap": bootstrap_result,
        "limitations": [
            "The current MobileNetV2 model was trained on PlantVillage and is not validated for every crop or field condition.",
            "Model softmax scores are uncalibrated and are not disease probabilities.",
            "Severity segmentation is not implemented by this classifier.",
            "The Monitoring Agent is deferred and is not run in this phase.",
            "Treatment remains blocked unless exact crop-disease evidence passes the independent safety gate.",
        ],
    }
