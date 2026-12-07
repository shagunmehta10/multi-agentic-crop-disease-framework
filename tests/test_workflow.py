from crop_disease.workflow import workflow


def test_workflow_does_not_invent_a_diagnosis_without_a_model():
    result = workflow.invoke({"image_path": "sample-leaf.jpg", "messages": []})

    assert result["status"] == "vision_model_not_configured"
    assert "diagnosis" not in result
    assert any("No disease prediction" in message for message in result["messages"])


def test_workflow_requests_an_image_when_missing():
    result = workflow.invoke({"messages": []})

    assert result["status"] == "awaiting_image"
    assert "Upload a leaf image" in result["messages"][0]
