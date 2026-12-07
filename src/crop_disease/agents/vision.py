"""Vision-agent boundary.

The trained classifier is intentionally not simulated. Until a model is trained
and loaded, this node marks inference as pending rather than inventing a disease.
"""

from crop_disease.state import CropWorkflowState


def vision_agent(state: CropWorkflowState) -> CropWorkflowState:
    if not state.get("image_path"):
        return {"status": "awaiting_image", "messages": ["Upload a leaf image to begin diagnosis."]}

    return {
        "status": "vision_model_not_configured",
        "messages": [
            "Image received, but no trained vision model is configured yet. "
            "No disease prediction has been generated."
        ],
    }
