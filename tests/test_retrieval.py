import json

from crop_disease.services.retrieval import load_documents, retrieve_evidence, validate_document


def _doc(identifier, title, scope="general", crop="all", disease="general"):
    return {
        "id": identifier,
        "title": title,
        "scope": scope,
        "crop": crop,
        "disease": disease,
        "content": title,
        "publisher": "Agricultural Extension",
        "url": "https://example.org/" + identifier,
    }


def test_retrieval_returns_source_provenance():
    results = retrieve_evidence("Tomato", "Early blight", [_doc("ipm", "Integrated pest management")])
    assert results
    assert results[0]["id"] == "ipm"
    assert results[0]["url"] == "https://example.org/ipm"
    assert results[0]["publisher"] == "Agricultural Extension"
    assert results[0]["retrieval_method"] in {"tfidf_cosine", "lexical_fallback"}


def test_retrieval_ranks_relevant_crop_disease_source_first():
    docs = [
        _doc("generic", "General plant health and crop care"),
        _doc("tomato-blight", "Tomato early blight management", "crop_disease", "Tomato", "Early blight"),
    ]
    results = retrieve_evidence("Tomato", "Early blight", docs)
    assert results[0]["id"] == "tomato-blight"


def test_invalid_source_records_are_excluded():
    invalid = _doc("bad", "Plant disease guide")
    invalid["url"] = "javascript:alert(1)"
    assert validate_document(invalid) is False
    assert retrieve_evidence("Tomato", "Early blight", [invalid]) == []


def test_load_documents_reads_only_valid_records(tmp_path):
    path = tmp_path / "kb.json"
    valid = _doc("valid", "Plant health")
    invalid = {"id": "missing-metadata"}
    path.write_text(json.dumps([valid, invalid]), encoding="utf-8")
    assert load_documents(path) == [valid]


def test_top_k_must_be_positive():
    try:
        retrieve_evidence("Tomato", "Early blight", [], top_k=0)
    except ValueError as exc:
        assert "top_k" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_only_full_text_reviewed_records_can_authorize_treatment():
    from crop_disease.agents.treatment import treatment_agent

    documents = load_documents()
    disease_sources = [item for item in documents if item.get("scope") == "crop_disease"]
    assert disease_sources
    assert all(
        (item.get("treatment_authorization") is True and item.get("review_status") == "reviewed_full_text")
        or item.get("treatment_authorization") is False
        for item in disease_sources
    )
    strawberry = next(item for item in disease_sources if item["crop"] == "Strawberry")
    result = treatment_agent({
        "diagnosis": {"crop": "Strawberry", "disease": "Leaf scorch"},
        "evidence_status": "disease_specific_evidence_available",
        "retrieved_evidence": [strawberry],
    })
    assert result["status"] == "treatment_requires_review"
    assert result["treatment_plan"]["draft"]["type"] == "cultural_guidance_only"
    assert len(result["treatment_plan"]["draft"]["items"]) >= 3
    assert result["treatment_plan"]["chemical_dosages_generated"] is False
