def test_active_workflow_stops_after_treatment_and_does_not_run_monitoring():
    from crop_disease.workflow import workflow

    nodes = workflow.get_graph().nodes
    assert {"vision", "reasoning", "treatment", "report"}.issubset(nodes)
    assert "monitoring" not in nodes
    assert "feedback" not in nodes
