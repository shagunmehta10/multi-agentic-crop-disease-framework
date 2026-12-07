"""Reasoning agent: contextual analysis backed by retrieved evidence."""
from crop_disease.state import CropWorkflowState


def reasoning_agent(state: CropWorkflowState) -> CropWorkflowState:
    if not state.get("diagnosis"):
        return {"status": "reasoning_blocked", "messages": ["Reasoning requires a validated vision diagnosis."]}
    if not state.get("retrieved_evidence"):
        return {"status": "evidence_required", "messages": ["Retrieve verified crop-specific agricultural evidence before treatment planning."]}
    return {"status": "reasoning_complete", "messages": ["Diagnosis and retrieved evidence are ready for treatment planning."]}
