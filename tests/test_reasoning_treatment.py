import pytest

from crop_disease.agents.reasoning import reasoning_agent
from crop_disease.agents.treatment import treatment_agent


@pytest.mark.asyncio
async def test_reasoning_does_not_treat_general_ipm_as_disease_specific(monkeypatch):
    monkeypatch.setattr(
        "crop_disease.agents.reasoning.retrieve_evidence",
        lambda crop, disease: [{
            "id": "FAO-IPM", "scope": "general", "publisher": "FAO",
            "url": "https://example.org/ipm",
        }],
    )
    result = await reasoning_agent({"diagnosis": {"crop": "Tomato", "disease": "Early blight"}})
    assert result["status"] == "evidence_insufficient"
    assert result["evidence_status"] == "disease_specific_evidence_missing"


def test_treatment_blocks_general_guidance_only():
    result = treatment_agent({
        "diagnosis": {"crop": "Tomato", "disease": "Early blight"},
        "evidence_status": "disease_specific_evidence_missing",
        "retrieved_evidence": [{"id": "FAO-IPM", "scope": "general", "url": "https://example.org"}],
    })
    assert result["status"] == "treatment_blocked"
    assert result["treatment_plan"]["draft"] is None


def test_treatment_blocks_mismatched_crop_or_disease_even_if_flag_is_set():
    result = treatment_agent({
        "diagnosis": {"crop": "Tomato", "disease": "Early blight"},
        "evidence_status": "disease_specific_evidence_available",
        "retrieved_evidence": [{
            "id": "ICAR-123", "title": "Potato late blight guide", "scope": "crop_disease",
            "crop": "Potato", "disease": "Late blight", "publisher": "ICAR",
            "url": "https://example.org/icar",
            "treatment_authorization": True, "review_status": "reviewed_full_text",
        }],
    })
    assert result["status"] == "treatment_blocked"


def test_abstract_only_sources_cannot_authorize_treatment():
    result = treatment_agent({
        "diagnosis": {"crop": "Tomato", "disease": "Early blight"},
        "evidence_status": "disease_specific_evidence_available",
        "retrieved_evidence": [{
            "id": "ICAR-123", "title": "Tomato early blight management",
            "scope": "crop_disease", "crop": "Tomato", "disease": "Early blight",
            "publisher": "ICAR", "url": "https://example.org/icar",
            "treatment_authorization": False,
            "review_status": "abstract_checked_full_text_not_yet_reviewed",
        }],
    })
    assert result["status"] == "treatment_blocked"


def test_specific_reviewed_sources_still_require_expert_review():
    result = treatment_agent({
        "diagnosis": {"crop": "Tomato", "disease": "Early blight"},
        "evidence_status": "disease_specific_evidence_available",
        "retrieved_evidence": [{
            "id": "ICAR-123", "title": "Tomato early blight management",
            "scope": "crop_disease", "crop": "Tomato", "disease": "Early blight",
            "publisher": "ICAR", "url": "https://example.org/icar",
            "treatment_authorization": True, "review_status": "reviewed_full_text",
        }],
    })
    assert result["status"] == "treatment_requires_review"
    assert result["treatment_plan"]["requires_expert_review"] is True
    assert result["treatment_plan"]["chemical_dosages_generated"] is False


@pytest.mark.asyncio
async def test_apple_black_rot_retrieves_reviewed_evidence_and_scoped_guidance(monkeypatch):
    reviewed = [{
        "id": "NIPHM-APPLE-BLACK-ROT-2014",
        "title": "AESA Based IPM Package for Apple",
        "scope": "crop_disease",
        "crop": "Apple",
        "disease": "Black rot",
        "publisher": "National Institute of Plant Health Management (NIPHM), Government of India",
        "url": "https://niphm.gov.in/IPMPackages/Apple.pdf",
        "review_status": "reviewed_full_text",
        "treatment_authorization": True,
        "treatment_authorization_scope": "cultural_guidance_only",
        "cultural_guidance": [
            "Avoid unnecessary mechanical injury during orchard pruning."
        ],
    }]
    monkeypatch.setattr(
        "crop_disease.agents.reasoning.retrieve_evidence",
        lambda crop, disease: reviewed,
    )
    state = await reasoning_agent({
        "diagnosis": {"crop": "Apple", "disease": "Black rot"}
    })
    assert state["evidence_status"] == "disease_specific_evidence_available"
    treatment = treatment_agent({
        "diagnosis": {"crop": "Apple", "disease": "Black rot"},
        "evidence_status": state["evidence_status"],
        "retrieved_evidence": state["retrieved_evidence"],
    })
    assert treatment["status"] == "treatment_requires_review"
    assert treatment["treatment_plan"]["draft"]["type"] == "cultural_guidance_only"
    assert treatment["treatment_plan"]["chemical_dosages_generated"] is False


def test_apple_black_rot_does_not_unlock_unverified_chemical_recommendations():
    result = treatment_agent({
        "diagnosis": {"crop": "Apple", "disease": "Black rot"},
        "evidence_status": "disease_specific_evidence_available",
        "retrieved_evidence": [{
            "id": "NIPHM-APPLE-BLACK-ROT-2014",
            "title": "AESA Based IPM Package for Apple",
            "scope": "crop_disease",
            "crop": "Apple",
            "disease": "Black rot",
            "publisher": "NIPHM",
            "url": "https://niphm.gov.in/IPMPackages/Apple.pdf",
            "review_status": "reviewed_full_text",
            "treatment_authorization": True,
            "treatment_authorization_scope": "cultural_guidance_only",
            "cultural_guidance": ["Avoid unnecessary mechanical injury."],
        }],
    })
    assert result["treatment_plan"]["chemical_dosages_generated"] is False
    assert result["treatment_plan"]["requires_expert_review"] is True
