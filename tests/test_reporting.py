from crop_disease.services.reporting import build_case_report


def test_report_separates_prediction_from_confirmed_diagnosis():
    report = build_case_report({
        "status": "diagnosis_generated",
        "diagnosis": {
            "crop": "Tomato",
            "disease": "Early blight",
            "confidence": 0.91,
            "score_interpretation": "uncalibrated_softmax_score_not_a_clinical_or_field_probability",
        },
        "messages": ["Prediction generated."],
    })
    assert report["diagnosis"]["interpretation"].startswith("Research model prediction")
    assert report["diagnosis"]["confidence"] == 0.91
    assert report["evidence"]["status"] == "not_evaluated"
    assert report["treatment"] is None


def test_report_only_exposes_valid_deduplicated_source_citations():
    report = build_case_report({
        "status": "evidence_insufficient",
        "diagnosis": {"crop": "Tomato", "disease": "Early blight"},
        "retrieved_evidence": [
            {
                "id": "good", "title": "Tomato early blight", "publisher": "Extension",
                "url": "https://example.org/guide", "scope": "crop_disease",
                "crop": "Tomato", "disease": "Early blight",
                "treatment_authorization": False, "review_status": "abstract_only",
                "retrieval_score": 0.7,
            },
            {
                "id": "good", "title": "Duplicate citation", "publisher": "Extension",
                "url": "https://example.org/guide", "scope": "crop_disease",
                "crop": "Tomato", "disease": "Early blight",
            },
            {
                "id": "bad-url", "title": "Unsafe URL", "publisher": "Unknown",
                "url": "javascript:alert(1)", "scope": "general",
            },
            {
                "id": "wrong-disease", "title": "Potato late blight", "publisher": "Extension",
                "url": "https://example.org/potato", "scope": "crop_disease",
                "crop": "Potato", "disease": "Late blight",
            },
        ],
    })
    sources = report["evidence"]["sources"]
    assert [item["id"] for item in sources] == ["good", "wrong-disease"]
    assert sources[0]["matches_predicted_crop_and_disease"] is True
    assert sources[0]["treatment_authorized_by_record"] is False
    assert sources[1]["matches_predicted_crop_and_disease"] is False
    assert "javascript:" not in str(report)


def test_report_keeps_follow_up_user_reported_without_weather_context():
    report = build_case_report({
        "status": "follow_up_recorded",
        "weather_context": {"latitude": 30.7, "longitude": 76.7},
        "follow_up": {"observed_on": "2026-12-06", "reported_trend": "worsening"},
        "messages": ["Review requested."],
    })
    assert "weather" not in report
    assert report["follow_up"]["source"] == "user_reported"
    assert "not an automated image comparison" in report["follow_up"]["interpretation"].lower()


def test_report_handles_no_model_or_evidence():
    report = build_case_report({
        "status": "vision_model_not_configured",
        "messages": ["Model missing."],
    })
    assert report["diagnosis"] is None
    assert report["evidence"]["sources"] == []
    assert report["treatment"] is None


def test_report_matches_sources_using_reasoning_canonical_labels():
    source = {
        "id": "cherry-powdery-mildew",
        "title": "Cherry powdery mildew extension guide",
        "publisher": "University Extension",
        "url": "https://example.org/cherry-powdery-mildew",
        "scope": "crop_disease",
        "crop": "Cherry (including sour)",
        "disease": "Powdery mildew",
        "review_status": "full_text_review_pending",
        "treatment_authorization": False,
    }
    report = build_case_report({
        "diagnosis": {"crop": "Cherry", "disease": "Powdery mildew"},
        "reasoning_summary": {
            "crop": "Cherry (including sour)",
            "disease": "Powdery mildew",
            "sources": [{"id": "cherry-powdery-mildew"}],
        },
        "retrieved_evidence": [source],
    })
    citation = report["evidence"]["sources"][0]
    assert citation["matches_predicted_crop_and_disease"] is True
    assert citation["review_status"] == "full_text_review_pending"
    assert citation["treatment_authorized_by_record"] is False
