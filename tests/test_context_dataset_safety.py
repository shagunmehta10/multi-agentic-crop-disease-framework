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



def test_context_retrieval_returns_exact_crop_and_disease_matches(monkeypatch):
    import crop_disease.services.retrieval as retrieval

    context = [{
        "id": "IXR-tomato_1",
        "title": "Tomato — Late blight",
        "crop": "Tomato",
        "disease": "Late blight",
        "scope": "crop_disease",
        "content": "Late blight symptoms and management guidance.",
        "publisher": "IXR dataset authors",
        "url": "https://huggingface.co/datasets/ixrbhii/crop-disease-qa",
        "dataset_source": "IXR-Crop-Disease-QA",
        "treatment_authorization": False,
    }]
    monkeypatch.setattr(retrieval, "load_context_documents", lambda: context)
    matches = retrieval.retrieve_context_documents("Tomato", "Late blight")
    assert len(matches) == 1
    assert matches[0]["retrieval_method"] == "exact_crop_disease_context_lexical"
    assert matches[0]["treatment_authorization"] is False
