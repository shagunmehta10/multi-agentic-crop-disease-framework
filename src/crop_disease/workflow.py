"""LangGraph pipeline for automated, dataset-driven crop intelligence.

The pipeline is intentionally conservative: it summarises installed data,
checks evidence coverage, blocks unsupported treatment advice, and reports
whether longitudinal records are sufficient for monitoring.
"""
from __future__ import annotations

from typing import Any, TypedDict
from langgraph.graph import END, START, StateGraph

from crop_disease.services.dataset_catalog import analyse_datasets, inspect_dataset_directory


class DatasetWorkflowState(TypedDict, total=False):
    catalog: dict[str, Any]
    analysis: dict[str, Any]
    reasoning: dict[str, Any]
    treatment: dict[str, Any]
    monitoring: dict[str, Any]
    status: str
    messages: list[str]


def dataset_ingestion_agent(state: DatasetWorkflowState) -> DatasetWorkflowState:
    catalog = inspect_dataset_directory()
    analysis = analyse_datasets()
    return {
        "catalog": catalog,
        "analysis": analysis,
        "status": "datasets_loaded" if analysis.get("usable_datasets") else "no_usable_datasets",
        "messages": [catalog.get("message", "Dataset scan completed.")],
    }


def dataset_reasoning_agent(state: DatasetWorkflowState) -> DatasetWorkflowState:
    analysis = state.get("analysis", {})
    usable = analysis.get("usable_datasets", 0)
    coverage = []
    for dataset in analysis.get("datasets", []):
        coverage.append({
            "dataset": dataset.get("dataset"),
            "environment_fields": dataset.get("environment_fields", []),
            "has_date": dataset.get("date_field_available", False),
            "has_location": dataset.get("location_field_available", False),
        })
    if not usable:
        status = "insufficient_data"
        message = "No installed dataset with both crop and disease fields was found."
    else:
        status = "descriptive_evidence_available"
        message = "Crop and disease records were summarised. This does not establish disease causation or forecast risk."
    return {
        "reasoning": {
            "status": status,
            "records": analysis.get("records_with_crop_and_disease", 0),
            "crop_count": analysis.get("crop_count", 0),
            "disease_label_count": analysis.get("disease_label_count", 0),
            "source_coverage": coverage,
            "weather_join_performed": False,
            "soil_join_performed": False,
        },
        "messages": [message],
    }


def dataset_treatment_agent(state: DatasetWorkflowState) -> DatasetWorkflowState:
    # No treatment is generated from class counts or correlations alone.
    return {
        "treatment": {
            "status": "expert_review_required",
            "recommendations": [],
            "chemical_dosages_generated": False,
            "reason": "No case-specific diagnosis and approved regional treatment source have been validated by this dataset summary.",
        },
        "messages": ["Treatment advice is withheld until disease-specific, region-appropriate guidance is verified."],
    }


def dataset_monitoring_agent(state: DatasetWorkflowState) -> DatasetWorkflowState:
    datasets = (state.get("analysis") or {}).get("datasets", [])
    longitudinal = [d.get("dataset") for d in datasets if d.get("date_field_available") and d.get("location_field_available")]
    return {
        "monitoring": {
            "status": "longitudinal_data_available_for_review" if longitudinal else "awaiting_linked_observations",
            "candidate_datasets": longitudinal,
            "automatic_outcome_comparison": False,
            "reason": "A valid farm/plot identifier and ordered observation dates are needed before comparing outcomes.",
        },
        "messages": ["Monitoring readiness was checked. No disease progression or treatment effectiveness is inferred from unlinked records."],
    }


def build_dataset_workflow():
    graph = StateGraph(DatasetWorkflowState)
    graph.add_node("ingestion", dataset_ingestion_agent)
    graph.add_node("reasoning", dataset_reasoning_agent)
    graph.add_node("treatment", dataset_treatment_agent)
    graph.add_node("monitoring", dataset_monitoring_agent)
    graph.add_edge(START, "ingestion")
    graph.add_edge("ingestion", "reasoning")
    graph.add_edge("reasoning", "treatment")
    graph.add_edge("treatment", "monitoring")
    graph.add_edge("monitoring", END)
    return graph.compile()


dataset_workflow = build_dataset_workflow()
