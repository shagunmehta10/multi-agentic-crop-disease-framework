"""LangGraph orchestration for the four crop-health agents."""
from langgraph.graph import END, START, StateGraph

from crop_disease.agents import (
    monitoring_agent,
    reasoning_agent,
    treatment_agent,
    vision_agent,
)
from crop_disease.state import CropWorkflowState


def _after_vision(state: CropWorkflowState) -> str:
    """Only continue when vision produced a usable diagnosis."""
    return "reasoning" if state.get("diagnosis") else END


def _after_reasoning(state: CropWorkflowState) -> str:
    """Only continue when the reasoning stage found qualifying evidence."""
    return (
        "treatment"
        if state.get("evidence_status") == "disease_specific_evidence_available"
        else END
    )


def _after_treatment(state: CropWorkflowState) -> str:
    """Monitoring follows only a completed expert-review gate."""
    plan = state.get("treatment_plan") or {}
    return "monitoring" if plan.get("status") == "treatment_requires_review" else END


def build_workflow():
    graph = StateGraph(CropWorkflowState)
    graph.add_node("vision", vision_agent)
    graph.add_node("reasoning", reasoning_agent)
    graph.add_node("treatment", treatment_agent)
    graph.add_node("monitoring", monitoring_agent)

    graph.add_edge(START, "vision")
    graph.add_conditional_edges("vision", _after_vision, {"reasoning": "reasoning", END: END})
    graph.add_conditional_edges("reasoning", _after_reasoning, {"treatment": "treatment", END: END})
    graph.add_conditional_edges("treatment", _after_treatment, {"monitoring": "monitoring", END: END})
    graph.add_edge("monitoring", END)
    return graph.compile()


workflow = build_workflow()
