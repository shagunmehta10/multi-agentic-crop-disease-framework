"""LangGraph orchestration for the four crop-health agents."""

from langgraph.graph import END, START, StateGraph

from crop_disease.agents.vision import vision_agent
from crop_disease.state import CropWorkflowState


def reasoning_agent(state: CropWorkflowState) -> CropWorkflowState:
    # Implemented after verified diagnosis and agricultural retrieval are ready.
    return {"status": "reasoning_pending", "messages": ["Reasoning agent is awaiting a validated diagnosis and evidence."]}


def treatment_agent(state: CropWorkflowState) -> CropWorkflowState:
    # Treatment generation must be grounded in verified, regional guidance.
    return {"status": "treatment_pending", "messages": ["Treatment agent is not enabled until verified evidence is available."]}


def monitoring_agent(state: CropWorkflowState) -> CropWorkflowState:
    return {"status": "monitoring_pending", "messages": ["Monitoring agent will compare follow-up observations once enabled."]}


def _after_vision(state: CropWorkflowState) -> str:
    if state.get("diagnosis"):
        return "reasoning"
    return END


def build_workflow():
    graph = StateGraph(CropWorkflowState)
    graph.add_node("vision", vision_agent)
    graph.add_node("reasoning", reasoning_agent)
    graph.add_node("treatment", treatment_agent)
    graph.add_node("monitoring", monitoring_agent)
    graph.add_edge(START, "vision")
    graph.add_conditional_edges("vision", _after_vision, {"reasoning": "reasoning", END: END})
    graph.add_edge("reasoning", "treatment")
    graph.add_edge("treatment", "monitoring")
    graph.add_edge("monitoring", END)
    return graph.compile()


workflow = build_workflow()
