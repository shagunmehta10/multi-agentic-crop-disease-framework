import pytest

from crop_disease.agents.reasoning import reasoning_agent


def test_reasoning_keeps_matching_plantexpert_cards_as_context(monkeypatch):
    card = {
        "id": "PLANTEXPERT-test",
        "title": "Tomato — Early blight",
        "crop": "Tomato",
        "disease": "Early blight",
        "scope": "crop_disease",
        "publisher": "PlantExpertVQA authors",
        "url": "https://huggingface.co/datasets/SyedNazmusSakib/PlantExpertVQA",
        "dataset_source": "PlantExpertVQA",
        "treatment_authorization": False,
        "review_status": "dataset_expert_review_reported_card_level_local_review_pending",
    }
    monkeypatch.setattr(
        "crop_disease.agents.reasoning.retrieve_evidence",
        lambda *_args: [],
    )
    monkeypatch.setattr(
        "crop_disease.agents.reasoning.retrieve_context_documents",
        lambda *_args, **_kwargs: [card],
    )

    result = reasoning_agent({
        "diagnosis": {"crop": "Tomato", "disease": "Early blight"},
    })

    assert result["status"] == "evidence_insufficient"
    assert result["evidence_status"] == "disease_specific_evidence_missing"
    assert result["retrieved_evidence"] == [card]
    assert result["reasoning_summary"]["context_card_count"] == 1
    assert result["reasoning_summary"]["verified_treatment_source_count"] == 0


def test_reasoning_does_not_treat_context_card_as_verified_source(monkeypatch):
    card = {
        "id": "PLANTEXPERT-test",
        "title": "Tomato — Early blight",
        "crop": "Tomato",
        "disease": "Early blight",
        "scope": "crop_disease",
        "publisher": "PlantExpertVQA authors",
        "url": "https://huggingface.co/datasets/SyedNazmusSakib/PlantExpertVQA",
        "dataset_source": "PlantExpertVQA",
        "treatment_authorization": False,
        "review_status": "dataset_expert_review_reported_card_level_local_review_pending",
    }
    verified = {
        **card,
        "id": "extension-full-text",
        "publisher": "Agricultural Extension",
        "url": "https://example.org/tomato-early-blight",
        "dataset_source": None,
        "treatment_authorization": True,
        "review_status": "reviewed_full_text",
    }
    monkeypatch.setattr(
        "crop_disease.agents.reasoning.retrieve_evidence",
        lambda *_args: [card, verified],
    )
    monkeypatch.setattr(
        "crop_disease.agents.reasoning.retrieve_context_documents",
        lambda *_args, **_kwargs: [card],
    )

    result = reasoning_agent({
        "diagnosis": {"crop": "Tomato", "disease": "Early blight"},
    })

    assert result["evidence_status"] == "disease_specific_evidence_available"
    assert {item["id"] for item in result["retrieved_evidence"]} == {
        "PLANTEXPERT-test", "extension-full-text"
    }
    assert result["reasoning_summary"]["context_card_count"] == 1
    assert result["reasoning_summary"]["specific_source_count"] == 1
