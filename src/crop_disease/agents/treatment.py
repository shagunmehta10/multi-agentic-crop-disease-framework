"""Treatment agent: conservative source-grounded draft gate."""
from crop_disease.state import CropWorkflowState


def treatment_agent(state: CropWorkflowState) -> CropWorkflowState:
    if not state.get("diagnosis"):
        return {
            "status": "treatment_blocked",
            "messages": ["Treatment is blocked because no vision prediction is available."],
        }

    evidence = state.get("retrieved_evidence") or []
    specific = [
        item for item in evidence
        if item.get("scope") == "crop_disease"
        and item.get("url")
        and item.get("publisher")
    ]
    if state.get("evidence_status") != "disease_specific_evidence_available" or not specific:
        return {
            "status": "treatment_blocked",
            "treatment_plan": {
                "draft": None,
                "requires_expert_review": True,
                "reason": "No verified crop- and disease-specific source is available.",
                "general_guidance_only": True,
            },
            "messages": [
                "No treatment recommendation was generated. General IPM sources are not sufficient to prescribe disease-specific action."
            ],
        }

    # This stage intentionally does not generate chemical rates or prescriptions.
    # It packages source records for a qualified reviewer to interpret.
    return {
        "status": "treatment_requires_review",
        "treatment_plan": {
            "draft": None,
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
