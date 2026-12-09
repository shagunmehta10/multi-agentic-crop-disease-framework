"""Treatment agent: conservative source-grounded expert-review gate."""
from crop_disease.state import CropWorkflowState
from crop_disease.services.retrieval import validate_document


def _is_healthy_prediction(disease: str) -> bool:
    normalized = " ".join(str(disease).replace("_", " ").casefold().split())
    return normalized in {"healthy", "healthy leaf", "no disease", "no disease detected"}


def _region_matches(source_region: str, location: str | None) -> bool:
    """Require a known field location for regional treatment guidance."""
    region = " ".join(str(source_region or "").casefold().replace(":", " ").replace(",", " ").split())
    if region in {"global", "worldwide", "international"}:
        return True
    if not location:
        return False
    place = " ".join(str(location).casefold().replace(":", " ").replace(",", " ").split())
    region_terms = region.split()
    place_terms = place.split()
    return bool(region_terms) and all(term in place_terms for term in region_terms)


def treatment_agent(state: CropWorkflowState) -> CropWorkflowState:
    diagnosis = state.get("diagnosis") or {}
    crop = str(diagnosis.get("crop", "")).casefold()
    disease = str(diagnosis.get("disease", "")).strip()
    evidence = state.get("retrieved_evidence") or []

    if diagnosis and _is_healthy_prediction(disease):
        return {
            "status": "treatment_not_indicated",
            "treatment_status": "not_indicated",
            "treatment_plan": {
                "draft": None,
                "status": "not_indicated",
                "requires_expert_review": False,
                "reason": "The Vision Agent predicted a healthy class; no disease-specific treatment is indicated by this result.",
                "general_guidance_only": True,
                "chemical_dosages_generated": False,
            },
            "messages": [
                "No treatment is indicated for a healthy-class prediction. This classifier result does not guarantee the plant is disease-free; monitor for visible symptoms."
            ],
        }

    # Re-check source scope and exact crop/disease match here; never trust only
    # the upstream evidence_status flag.
    specific = [
        item for item in evidence
        if item.get("scope") == "crop_disease"
        and str(item.get("crop", "")).casefold() == crop
        and str(item.get("disease", "")).casefold() == crop_disease_casefold(disease)
        and item.get("url")
        and item.get("publisher")
        and validate_document(item)
        and item.get("treatment_authorization") is True
        and item.get("review_status") == "reviewed_full_text"
        and _region_matches(item.get("region", ""), state.get("location"))
    ]
    if not diagnosis:
        reason = "No vision prediction is available."
    elif state.get("evidence_status") != "disease_specific_evidence_available" or not specific:
        region_matched = [
            item for item in evidence
            if item.get("scope") == "crop_disease"
            and str(item.get("crop", "")).casefold() == crop
            and str(item.get("disease", "")).casefold() == crop_disease_casefold(disease)
            and item.get("treatment_authorization") is True
            and item.get("review_status") == "reviewed_full_text"
        ]
        if region_matched and not state.get("location"):
            reason = "A reviewed treatment reference exists, but the farm location is missing. Regional guidance cannot be approved without a verified location."
        elif region_matched:
            reason = "No reviewed treatment reference matches the farm region."
        else:
            reason = "No verified source exactly matching the predicted crop and disease is available."
    else:
        reason = None

    if reason:
        return {
            "status": "treatment_blocked",
            "treatment_status": "treatment_blocked",
            "treatment_plan": {
                "draft": None,
                "status": "treatment_blocked",
                "requires_expert_review": True,
                "reason": reason,
                "general_guidance_only": True,
                "chemical_dosages_generated": False,
            },
            "messages": [
                "No treatment recommendation was generated. General, unreviewed, regional-mismatched or unauthorized sources cannot authorize disease-specific action."
            ],
        }

    cultural_guidance = []
    for item in specific:
        if item.get("treatment_authorization_scope") != "cultural_guidance_only":
            continue
        for guidance in item.get("cultural_guidance", []):
            if isinstance(guidance, str) and guidance.strip() and guidance not in cultural_guidance:
                cultural_guidance.append(guidance.strip())

    draft = (
        {"type": "cultural_guidance_only", "items": cultural_guidance}
        if cultural_guidance else None
    )
    return {
        "status": "treatment_requires_review",
        "treatment_status": "treatment_requires_review",
        "treatment_plan": {
            "draft": draft,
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
            "limitations": [
                "Classifier output is not a confirmed diagnosis.",
                "Cultural guidance must be checked against local field conditions.",
                "No pesticide product, rate, or spray schedule is recommended.",
            ],
        },
        "messages": [
            "Reviewed crop- and disease-specific evidence is available for expert review. No pesticide dosage or unverified prescription was generated."
        ],
    }


def crop_disease_casefold(value: str) -> str:
    return str(value).casefold()
