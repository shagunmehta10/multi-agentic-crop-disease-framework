from crop_disease.workflow import dataset_workflow


def test_dataset_workflow_handles_empty_dataset_directory(monkeypatch, tmp_path):
    from crop_disease.services import dataset_catalog

    monkeypatch.setattr(dataset_catalog, "DEFAULT_DATASET_DIR", tmp_path)
    result = dataset_workflow.invoke({"messages": []})

    assert result["status"] == "no_usable_datasets"
    assert result["reasoning"]["status"] == "insufficient_data"
    assert result["treatment"]["status"] == "expert_review_required"
    assert result["treatment"]["recommendations"] == []
    assert result["monitoring"]["status"] == "awaiting_linked_observations"


def test_dataset_workflow_summarises_crop_and_disease_records(monkeypatch, tmp_path):
    from crop_disease.services import dataset_catalog

    (tmp_path / "observations.csv").write_text(
        "crop,disease,temperature_c,soil_ph,date,location\n"
        "Wheat,Rust,24,6.8,2026-05-01,Punjab\n"
        "Rice,Blast,29,7.1,2026-05-02,Haryana\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(dataset_catalog, "DEFAULT_DATASET_DIR", tmp_path)
    result = dataset_workflow.invoke({"messages": []})

    assert result["status"] == "datasets_loaded"
    assert result["analysis"]["records_with_crop_and_disease"] == 2
    assert result["analysis"]["crop_count"] == 2
    assert result["reasoning"]["weather_join_performed"] is False
    assert result["reasoning"]["soil_join_performed"] is False
    assert result["treatment"]["chemical_dosages_generated"] is False
    assert result["monitoring"]["status"] == "longitudinal_data_available_for_review"
