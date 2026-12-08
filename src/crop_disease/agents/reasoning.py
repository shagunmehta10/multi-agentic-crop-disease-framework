"""Reasoning agent: combine diagnosis, explicit context and traceable evidence."""
from __future__ import annotations

from crop_disease.services.retrieval import retrieve_evidence
from crop_disease.state import CropWorkflowState


def reasoning_agent(state: CropWorkflowState) -> CropWorkflowState:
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
    exact_match = [
        item for item in evidence
        if item.get("scope") == "crop_disease"
        and item.get("dataset_source") != "PlantExpertVQA"
        and str(item.get("crop", "")).strip().casefold() == str(crop).strip().casefold()
        and str(item.get("disease", "")).strip().casefold() == str(disease).strip().casefold()
        and item.get("url") and item.get("publisher")
    ]
    # Evidence discovery and treatment permission are separate decisions.
    # A reviewed regional source can support reasoning even when it is not
    # authorised for treatment in the user's region.
    reviewed = [item for item in exact_match if item.get("review_status") == "reviewed_full_text"]
    authorised = [
        item for item in reviewed
        if item.get("treatment_authorization") is True
        and item.get("treatment_authorization_scope") == "cultural_guidance_only"
    ]
    general = [item for item in evidence if item.get("scope") == "general"]
    context_cards = [
        item for item in evidence
        if item.get("dataset_source") == "PlantExpertVQA"
        and str(item.get("crop", "")).strip().casefold() == str(crop).strip().casefold()
        and str(item.get("disease", "")).strip().casefold() == str(disease).strip().casefold()
    ]

    # Keep traceable exact-match sources for the report. Treatment independently
    # revalidates exact crop/disease, full-text review and authorization.
    retrieved = exact_match + context_cards + general
    summary = {
        "crop": crop,
        "disease": disease,
        "growth_stage": state.get("growth_stage"),
        "location": state.get("location"),
        "exact_match_source_count": len(exact_match),
        "specific_source_count": len(exact_match),
        "reviewed_source_count": len(reviewed),
        "treatment_authorized_source_count": len(authorised),
        "verified_treatment_source_count": len(authorised),
        "context_card_count": len(context_cards),
        "general_source_count": len(general),
        "sources": [
            {
                "id": item.get("id"),
                "title": item.get("title"),
                "publisher": item.get("publisher"),
                "url": item.get("url"),
                "region": item.get("region"),
                "review_status": item.get("review_status"),
                "treatment_authorized": item.get("treatment_authorization") is True,
            }
            for item in exact_match
        ],
        "limitations": [
            "A classifier prediction is not a laboratory-confirmed diagnosis.",
            "Evidence discovery does not imply treatment authorization.",
            "Regional guidance must be checked against current local extension advice.",
        ],
    }

    if not reviewed:
        return {
            "retrieved_evidence": retrieved,
            "evidence_status": "disease_specific_evidence_missing",
            "status": "evidence_insufficient",
            "reasoning_summary": summary,
            "messages": [
                f"No reviewed full-text source exactly matching {crop} — {disease} was found.",
                f"Retained {len(context_cards)} matching PlantExpertVQA context card(s) for research context only.",
                "General IPM references and dataset cards cannot authorize a treatment recommendation.",
            ],
        }

    return {
        "retrieved_evidence": retrieved,
        "evidence_status": "disease_specific_evidence_available",
        "status": "reasoning_complete",
        "reasoning_summary": summary,
        "messages": [
            f"Found {len(reviewed)} reviewed source(s) matching {crop} — {disease}; {len(authorised)} currently carry treatment authorization.",
            "Sources outside the user's region remain evidence context only; the Treatment Agent applies its own independent safety gate.",
        ],
    }
