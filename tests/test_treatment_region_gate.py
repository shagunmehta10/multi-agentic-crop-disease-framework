from crop_disease.agents.treatment import _region_matches, treatment_agent


def _approved_reference():
    return {
        "id": "TEST-APPLE-BLACK-ROT",
        "title": "Reviewed apple black rot guidance",
        "publisher": "Agricultural Extension Service",
        "url": "https://example.org/apple-black-rot",
        "scope": "crop_disease",
        "crop": "Apple",
        "disease": "Black rot",
        "region": "India: Haryana",
        "review_status": "reviewed_full_text",
        "treatment_authorization": True,
        "treatment_authorization_scope": "cultural_guidance_only",
        "cultural_guidance": ["Remove and safely dispose of infected plant material."],
    }


def test_regional_guidance_requires_matching_verified_location():
    assert _region_matches("India: Haryana", "Sohna, Haryana, India")
    assert not _region_matches("India: Haryana", "Punjab, Pakistan")
    assert not _region_matches("India", None)
    assert _region_matches("global", None)


def test_treatment_is_blocked_when_farm_location_is_missing():
    result = treatment_agent({
        "diagnosis": {"crop": "Apple", "disease": "Black rot"},
        "evidence_status": "disease_specific_evidence_available",
        "retrieved_evidence": [_approved_reference()],
    })
    assert result["treatment_status"] == "treatment_blocked"
    assert "location is missing" in result["treatment_plan"]["reason"]


def test_regional_cultural_guidance_requires_expert_review():
    result = treatment_agent({
        "diagnosis": {"crop": "Apple", "disease": "Black rot"},
        "location": "Sohna, Haryana, India",
        "evidence_status": "disease_specific_evidence_available",
        "retrieved_evidence": [_approved_reference()],
    })
    assert result["treatment_status"] == "treatment_requires_review"
    assert result["treatment_plan"]["requires_expert_review"] is True
    assert result["treatment_plan"]["chemical_dosages_generated"] is False
