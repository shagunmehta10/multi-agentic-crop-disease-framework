"""Reasoning agent: combine diagnosis, explicit context and traceable evidence."""
from __future__ import annotations

from crop_disease.services.retrieval import load_context_documents, retrieve_evidence
from crop_disease.state import CropWorkflowState


def _is_healthy_prediction(disease: str) -> bool:
    normalized = " ".join(str(disease).replace("_", " ").casefold().split())
    return normalized in {"healthy", "healthy leaf", "no disease", "no disease detected"}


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

    if _is_healthy_prediction(disease):
        summary = {
            "crop": crop,
            "disease": disease,
            "growth_stage": state.get("growth_stage"),
            "location": state.get("location"),
            "exact_match_source_count": 0,
            "specific_source_count": 0,
            "reviewed_source_count": 0,
            "treatment_authorized_source_count": 0,
            "verified_treatment_source_count": 0,
            "context_card_count": 0,
            "general_source_count": 0,
            "sources": [],
            "limitations": [
                "A healthy classifier prediction is not proof that the plant is disease-free.",
                "Recheck the plant if symptoms appear or worsen.",
            ],
        }
        return {
            "retrieved_evidence": [],
            "evidence_status": "not_applicable_healthy_prediction",
            "status": "reasoning_complete",
            "reasoning_summary": summary,
            "messages": [
                "The Vision Agent predicted a healthy class. Disease-specific evidence retrieval is not applicable, and no treatment should be suggested."
            ],
        }

    evidence = retrieve_evidence(crop, disease)
    # PlantExpertVQA's compact knowledge cards are a separate context lane.
    # They can enrich symptom comparison, but their records never enter the
    # authoritative evidence corpus or treatment authorization gate.
    context_documents = load_context_documents()
    exact_match = [
        item for item in evidence
        if item.get("scope") == "crop_disease"
        and item.get("dataset_source") not in {"PlantExpertVQA", "IXR-Crop-Disease-QA"}
        and str(item.get("crop", "")).strip().casefold() == str(crop).strip().casefold()
        and str(item.get("disease", "")).strip().casefold() == str(disease).strip().casefold()
        and item.get("url") and item.get("publisher")
    ]
    reviewed = [item for item in exact_match if item.get("review_status") == "reviewed_full_text"]
    authorised = [
        item for item in reviewed
        if item.get("treatment_authorization") is True
        and item.get("treatment_authorization_scope") == "cultural_guidance_only"
    ]
    general = [item for item in evidence if item.get("scope") == "general"]
    context_cards = [
        item for item in context_documents
        if item.get("dataset_source") in {"PlantExpertVQA", "IXR-Crop-Disease-QA"}
        and str(item.get("crop", "")).strip().casefold() == str(crop).strip().casefold()
        and str(item.get("disease", "")).strip().casefold() == str(disease).strip().casefold()
    ]

    retrieved = exact_match + context_cards + general
    summary = {
        "crop": crop,
        "disease": disease,
        "growth_stage": state.get("growth_stage"),
        "location": state.get("location"),
        "exact_match_source_count": len(exact_match),
        "specific_source_count": len(exact_match),
        "reviewed_source_count": len(reviewed),
        "full_text_review_pending_source_count": sum(
            1 for item in exact_match
            if item.get("review_status") != "reviewed_full_text"
        ),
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

    if not exact_match:
        return {
            "retrieved_evidence": retrieved,
            "evidence_status": "disease_specific_evidence_missing",
            "status": "evidence_insufficient",
            "reasoning_summary": summary,
            "messages": [
                f"No traceable source exactly matching {crop} — {disease} was found.",
                f"Retained {len(context_cards)} matching PlantExpertVQA context card(s) for research context only.",
                "General IPM references and dataset cards cannot authorize a treatment recommendation.",
            ],
        }

    if not reviewed:
        return {
            "retrieved_evidence": retrieved,
            "evidence_status": "disease_specific_evidence_available",
            "status": "reasoning_complete",
            "reasoning_summary": summary,
            "messages": [
                f"Found {len(exact_match)} exact crop-and-disease reference(s) for {crop} — {disease}.",
                "At least one reference still needs full-text review and local applicability checks; none of these records authorizes treatment.",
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
