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


def test_unreviewed_crop_disease_sources_cannot_authorize_treatment():
    from crop_disease.agents.treatment import treatment_agent

    card = {
        **_doc("context", "Tomato early blight knowledge card", "crop_disease", "Tomato", "Early blight"),
        "dataset_source": "PlantExpertVQA",
        "treatment_authorization": False,
        "review_status": "dataset_expert_review_reported_card_level_local_review_pending",
    }
    result = treatment_agent({
        "diagnosis": {"crop": "Tomato", "disease": "Early blight"},
        "evidence_status": "disease_specific_evidence_available",
        "retrieved_evidence": [card],
    })
    assert result["status"] == "treatment_blocked"
    assert result["treatment_plan"]["draft"] is None
    assert result["treatment_plan"]["requires_expert_review"] is True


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

def test_plant_expert_cards_are_excluded_from_authoritative_evidence(tmp_path):
    from crop_disease.services import retrieval
    path = tmp_path / "cards.jsonl"
    card = {"id":"card-2","crop":"tomato","disease":"early blight","symptoms":["concentric lesions"]}
    path.write_text(json.dumps(card) + "\n", encoding="utf-8")
    docs = retrieval.load_plant_expert_cards(path)
    assert docs and docs[0]["dataset_source"] == "PlantExpertVQA"
    assert retrieval.retrieve_evidence("tomato", "early blight", documents=docs) == []


def test_curated_evidence_loader_does_not_merge_plant_expert_cards(tmp_path, monkeypatch):
    from crop_disease.services import retrieval
    kb = tmp_path / "kb.json"
    kb.write_text(json.dumps([_doc("icar", "ICAR tomato guidance", "crop_disease", "Tomato", "Early blight")]), encoding="utf-8")
    cards = tmp_path / "cards.jsonl"
    cards.write_text(json.dumps({"id":"card-3","crop":"tomato","disease":"early blight"}) + "\n", encoding="utf-8")
    monkeypatch.setenv("PLANTEXPERT_KB_PATH", str(cards))
    loaded = retrieval.load_documents(kb)
    assert [item["id"] for item in loaded] == ["icar"]
    assert all(item.get("dataset_source") != "PlantExpertVQA" for item in loaded)


def test_healthy_prediction_skips_disease_evidence_and_treatment():
    from crop_disease.agents.reasoning import reasoning_agent
    from crop_disease.agents.treatment import treatment_agent

    state = {"diagnosis": {"crop": "Blueberry", "disease": "healthy"}}
    reasoning = reasoning_agent(state)
    assert reasoning["evidence_status"] == "not_applicable_healthy_prediction"
    assert reasoning["retrieved_evidence"] == []
    treatment = treatment_agent({**state, **reasoning})
    assert treatment["status"] == "treatment_not_indicated"
    assert treatment["treatment_status"] == "not_indicated"
    assert treatment["treatment_plan"]["draft"] is None


def test_exact_but_not_fully_reviewed_extension_source_is_reported_not_authorized():
    from crop_disease.agents.reasoning import reasoning_agent
    from crop_disease.agents.treatment import treatment_agent
    from crop_disease.agents import reasoning as reasoning_module

    source = {
        **_doc("extension", "Grape Black rot", "crop_disease", "Grape", "Black rot"),
        "review_status": "official_extension_reference_checked_full_text_review_pending",
        "treatment_authorization": False,
        "treatment_authorization_scope": "none",
    }
    state = {"diagnosis": {"crop": "Grape", "disease": "Black rot"}}
    original = reasoning_module.retrieve_evidence
    reasoning_module.retrieve_evidence = lambda crop, disease: [source]
    try:
        reasoning = reasoning_agent(state)
    finally:
        reasoning_module.retrieve_evidence = original
    assert reasoning["evidence_status"] == "disease_specific_evidence_available"
    assert reasoning["reasoning_summary"]["reviewed_source_count"] == 0
    assert reasoning["reasoning_summary"]["full_text_review_pending_source_count"] == 1
    treatment = treatment_agent({**state, **reasoning})
    assert treatment["status"] == "treatment_blocked"
    assert treatment["treatment_plan"]["draft"] is None


def test_extension_evidence_records_are_exact_and_non_authorizing():
    from pathlib import Path
    from crop_disease.services.retrieval import load_documents

    records = load_documents(Path("data/knowledge_base/agricultural_guidance.json"))
    expected = {
        ("Cherry (including sour)", "Powdery mildew"),
        ("Corn (maize)", "Cercospora leaf spot Gray leaf spot"),
        ("Grape", "Black rot"),
    }
    found = {(item["crop"], item["disease"]) for item in records}
    assert expected.issubset(found)
    for item in records:
        if (item.get("crop"), item.get("disease")) in expected:
            assert item["review_status"] == "official_extension_reference_checked_full_text_review_pending"
            assert item["treatment_authorization"] is False
