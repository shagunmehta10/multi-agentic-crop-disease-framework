import json

from crop_disease.agents.treatment import treatment_agent
from crop_disease.services.retrieval import _load_ixr_context_documents_cached


def test_ixr_qa_records_are_context_only_and_cannot_authorize_treatment(tmp_path):
    path = tmp_path / "ixr.jsonl"
    path.write_text(json.dumps({
        "id": "tomato_1",
        "crop": "Tomato",
        "disease": "Late blight",
        "question": "How can late blight be managed?",
        "answer": "Use locally appropriate integrated disease management.",
        "section": "management",
        "growth_stage": "all_stages",
    }) + "\n", encoding="utf-8")
    _load_ixr_context_documents_cached.cache_clear()
    docs = _load_ixr_context_documents_cached(str(path))
    _load_ixr_context_documents_cached.cache_clear()

    assert len(docs) == 1
    assert docs[0]["dataset_source"] == "IXR-Crop-Disease-QA"
    assert docs[0]["treatment_authorization"] is False

    result = treatment_agent({
        "diagnosis": {"crop": "Tomato", "disease": "Late blight"},
        "location": "Haryana, India",
        "evidence_status": "disease_specific_evidence_available",
        "retrieved_evidence": list(docs),
    })
    assert result["treatment_status"] == "treatment_blocked"
