"""Monitoring agent: checks for dated follow-up observations."""
from crop_disease.state import CropWorkflowState


def monitoring_agent(state: CropWorkflowState) -> CropWorkflowState:
    if not state.get("follow_up"):
        return {"status": "awaiting_follow_up", "messages": ["Save a dated follow-up image or observation to begin progression monitoring."]}
    return {"status": "follow_up_received", "messages": ["Follow-up data received. Progression comparison requires a validated image-analysis model."]}
