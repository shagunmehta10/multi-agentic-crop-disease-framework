"""Treatment agent: only drafts recommendations from supplied evidence."""
from crop_disease.state import CropWorkflowState


def treatment_agent(state: CropWorkflowState) -> CropWorkflowState:
    if not state.get("diagnosis") or not state.get("retrieved_evidence"):
        return {"status": "treatment_blocked", "messages": ["Treatment is blocked until diagnosis and verified agricultural evidence are available."]}
    return {
        "status": "treatment_requires_review",
        "treatment_plan": {"draft": None, "requires_expert_review": True, "source_count": len(state["retrieved_evidence"])},
        "messages": ["Evidence is available. A source-grounded treatment draft and expert review are required."],
    }
