"""Reasoning agent: combine diagnosis, explicit context and traceable evidence."""
from __future__ import annotations

from crop_disease.services.retrieval import retrieve_evidence
from crop_disease.state import CropWorkflowState


async def reasoning_agent(state: CropWorkflowState) -> CropWorkflowState:
    diagnosis = state.get("diagnosis")
    if not diagnosis:
        return {
            "status": "reasoning_blocked",
            "messages": ["Reasoning requires a vision prediction first."],
        }

    crop = state.get("crop_name") or diagnosis.get("crop")
    disease = diagnosis.get("disease")
    if not crop or not disease:
        return {
            "status": "reasoning_blocked",
            "messages": ["Crop and disease labels are required before evidence retrieval."],
        }

    evidence = retrieve_evidence(crop, disease)
    specific = [
        item for item in evidence
        if item.get("scope") == "crop_disease"
        and str(item.get("crop", "")).casefold() == str(crop).casefold()
        and str(item.get("disease", "")).casefold() == str(disease).casefold()
        and item.get("url") and item.get("publisher")
        and item.get("treatment_authorization") is True
        and item.get("review_status") == "reviewed_full_text"
    ]
    general = [item for item in evidence if item.get("scope") == "general"]
    context_cards = [
        item for item in evidence
        if item.get("dataset_source") == "PlantExpertVQA"
        and str(item.get("crop", "")).casefold() == str(crop).casefold()
        and str(item.get("disease", "")).casefold() == str(disease).casefold()
    ]

    # Keep all traceable retrieved context for reasoning and reporting. The
    # treatment agent independently filters this list using strict permissions.
    retrieved = specific + context_cards + general
    messages = []

    if not specific:
        return {
            "retrieved_evidence": retrieved,
            "evidence_status": "disease_specific_evidence_missing",
            "status": "evidence_insufficient",
            "reasoning_summary": {
                "crop": crop,
                "disease": disease,
                "verified_treatment_source_count": 0,
                "context_card_count": len(context_cards),
                "general_source_count": len(general),
                "note": "Context cards support research understanding only and do not authorize treatment.",
            },
            "messages": messages + [
                f"No verified crop- and disease-specific source was found for {crop} — {disease}.",
                f"Retained {len(context_cards)} matching PlantExpertVQA context card(s) for research context only.",
                "General IPM references and dataset cards cannot authorize a treatment recommendation.",
            ],
        }

    summary = {
        "crop": crop,
        "disease": disease,
        "growth_stage": state.get("growth_stage"),
        "location": state.get("location"),
        "specific_source_count": len(specific),
        "context_card_count": len(context_cards),
        "general_source_count": len(general),
        "limitations": [
            "A classifier prediction is not a laboratory-confirmed diagnosis.",
            "Recommendations must be checked against local extension guidance.",
        ],
    }
    return {
        "retrieved_evidence": retrieved,
        "evidence_status": "disease_specific_evidence_available",
        "reasoning_summary": summary,
        "status": "reasoning_complete",
        "messages": messages + [
            f"Retrieved {len(specific)} verified crop- and disease-specific source(s), {len(context_cards)} context card(s), and {len(general)} general source(s)."
        ],
    }
