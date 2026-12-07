"""Treatment agent: conservative source-grounded expert-review gate."""
from crop_disease.state import CropWorkflowState
from crop_disease.services.retrieval import validate_document


def treatment_agent(state: CropWorkflowState) -> CropWorkflowState:
    diagnosis = state.get("diagnosis") or {}
    crop = str(diagnosis.get("crop", "")).casefold()
    disease = str(diagnosis.get("disease", "")).casefold()
    evidence = state.get("retrieved_evidence") or []

    # Re-check source scope and exact crop/disease match here; never trust only
    # the upstream evidence_status flag.
    specific = [
        item for item in evidence
        if item.get("scope") == "crop_disease"
        and str(item.get("crop", "")).casefold() == crop
        and str(item.get("disease", "")).casefold() == disease
        and item.get("url")
        and item.get("publisher")
        and validate_document(item)
        and item.get("treatment_authorization") is True
        and item.get("review_status") == "reviewed_full_text"
    ]
    if not diagnosis:
        reason = "No vision prediction is available."
    elif state.get("evidence_status") != "disease_specific_evidence_available" or not specific:
        reason = "No verified source exactly matching the predicted crop and disease is available."
    else:
        reason = None

    if reason:
        return {
            "status": "treatment_blocked",
            "treatment_plan": {
                "draft": None,
                "status": "treatment_blocked",
                "requires_expert_review": True,
                "reason": reason,
                "general_guidance_only": True,
            },
            "messages": [
                "No treatment recommendation was generated. General or mismatched sources cannot authorize disease-specific action."
            ],
        }

    # This stage intentionally does not generate chemical rates or prescriptions.
    return {
        "status": "treatment_requires_review",
        "treatment_plan": {
            "draft": None,
            "status": "treatment_requires_review",
            "requires_expert_review": True,
            "source_count": len(specific),
            "sources": [
                {
                    "id": item.get("id"),
                    "title": item.get("title"),
                    "publisher": item.get("publisher"),
                    "url": item.get("url"),
                    "region": item.get("region"),
                }
                for item in specific
            ],
            "chemical_dosages_generated": False,
        },
        "messages": [
            "Disease-specific sources are available for expert review. No pesticide dosage or unverified prescription was generated."
        ],
    }
