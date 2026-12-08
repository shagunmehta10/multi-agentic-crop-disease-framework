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

import json
from crop_disease.services.retrieval import load_plant_expert_cards, retrieve_evidence

def test_plant_expert_card_is_context_not_treatment_authority(tmp_path):
    path = tmp_path / "cards.jsonl"
    card = {"id":"test-card","crop":"tomato","disease":"early blight","pathogen":{"name":"Alternaria solani"},"symptoms":["concentric leaf lesions"],"management":{"cultural":["remove infected debris"]}}
    path.write_text(json.dumps(card) + "\n", encoding="utf-8")
    docs = load_plant_expert_cards(path)
    assert len(docs) == 1
    item = docs[0]
    assert item["crop"] == "tomato" and item["disease"] == "early blight"
    assert item["scope"] == "crop_disease"
    assert item["treatment_authorization"] is False
    assert item["review_status"] != "reviewed_full_text"
    assert "Alternaria solani" in item["content"]

def test_plant_expert_cards_can_be_retrieved_for_context(tmp_path):
    from crop_disease.services import retrieval
    path = tmp_path / "cards.jsonl"
    card = {"id":"card-2","crop":"tomato","disease":"early blight","symptoms":["concentric lesions"]}
    path.write_text(json.dumps(card) + "\n", encoding="utf-8")
    docs = retrieval.load_plant_expert_cards(path)
    results = retrieval.retrieve_evidence("tomato", "early blight", documents=docs)
    assert results and results[0]["dataset_source"] == "PlantExpertVQA"
    assert results[0]["treatment_authorization"] is False
