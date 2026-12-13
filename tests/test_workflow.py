from crop_disease.workflow import discover_dataset_images


def test_dataset_image_discovery_uses_existing_files_only(tmp_path):
    (tmp_path / "Tomato___Early_blight").mkdir()
    (tmp_path / "Tomato___Early_blight" / "leaf.jpg").write_bytes(b"image")
    (tmp_path / "Tomato___Early_blight" / "notes.txt").write_text("not an image")
    found = discover_dataset_images(tmp_path)
    assert len(found) == 1
    assert found[0].name == "leaf.jpg"


def test_dataset_image_discovery_respects_limit(tmp_path):
    for name in ("a.jpg", "b.png", "c.webp"):
        (tmp_path / name).write_bytes(b"image")
    assert len(discover_dataset_images(tmp_path, limit=2)) == 2


def test_dataset_image_discovery_default_returns_more_than_one_safe_batch(tmp_path):
    for index in range(12):
        (tmp_path / f"crop-{index % 3}" / f"leaf-{index}.jpg").parent.mkdir(exist_ok=True)
        (tmp_path / f"crop-{index % 3}" / f"leaf-{index}.jpg").write_bytes(b"image")
    assert len(discover_dataset_images(tmp_path)) == 12


def test_dataset_batch_offset_selects_next_images_without_repeating(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import crop_disease.workflow as workflow_module

    paths = []
    for name in ("first.jpg", "second.jpg", "third.jpg"):
        path = tmp_path / name
        path.write_bytes(b"image")
        paths.append(path)
    monkeypatch.setattr(workflow_module, "discover_dataset_images", lambda root=None, limit=100000: paths)
    monkeypatch.setattr(workflow_module, "list_processed_dataset_sources", lambda: set())
    monkeypatch.setattr(workflow_module, "memory_status", lambda: {"available_mb": 100})
    monkeypatch.setattr(workflow_module, "memory_budget_exceeded", lambda: False)
    monkeypatch.setattr(workflow_module, "save_case", lambda report, crop=None, location=None, image_bytes=None: {"id": "case-1"})
    monkeypatch.setattr(workflow_module, "workflow", SimpleNamespace(invoke=lambda state: {
        "case_report": {"evidence": {"sources": []}, "treatment": {}},
        "diagnosis": {"crop": "Tomato", "disease": "healthy"},
        "status": "treatment_not_indicated",
        "evidence_status": "not_applicable_healthy_prediction",
        "treatment_status": "not_indicated",
        "monitoring_status": "awaiting_follow_up",
        "messages": [],
    }))
    result = workflow_module.run_dataset_vision_batch(root=tmp_path, limit=1, offset=1)
    assert result["images_processed"] == 1
    assert result["results"][0]["dataset_image"] == str(paths[1])
    assert result["offset"] == 1
    assert result["total_images_available"] == 3
    assert result["has_more"] is True



def test_dataset_batch_skips_previously_processed_image_without_skipping_next_image(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import os
    import crop_disease.workflow as workflow_module

    paths = []
    for name in ("already-processed.jpg", "new-image.jpg", "later-image.jpg"):
        path = tmp_path / name
        path.write_bytes(b"image")
        paths.append(path)
    processed = {os.path.normcase(os.path.abspath(str(paths[0])))}
    monkeypatch.setattr(workflow_module, "discover_dataset_images", lambda root=None, limit=100000: paths)
    monkeypatch.setattr(workflow_module, "list_processed_dataset_sources", lambda: processed)
    monkeypatch.setattr(workflow_module, "memory_status", lambda: {"available_mb": 100})
    monkeypatch.setattr(workflow_module, "memory_budget_exceeded", lambda: False)
    monkeypatch.setattr(workflow_module, "save_case", lambda report, crop=None, location=None, image_bytes=None: {"id": "case-new"})
    monkeypatch.setattr(workflow_module, "workflow", SimpleNamespace(invoke=lambda state: {
        "case_report": {"evidence": {"sources": []}, "treatment": {}},
        "diagnosis": {"crop": "Tomato", "disease": "healthy"},
        "status": "treatment_not_indicated",
        "evidence_status": "not_applicable_healthy_prediction",
        "treatment_status": "not_indicated",
        "monitoring_status": "awaiting_follow_up",
        "messages": [],
    }))

    result = workflow_module.run_dataset_vision_batch(root=tmp_path, limit=1, offset=0)
    assert result["images_processed"] == 1
    assert result["results"][0]["dataset_image"] == str(paths[1])
    assert result["next_offset"] == 2
    assert result["total_images_available"] == 3
    assert result["has_more"] is True


def test_dataset_batch_reports_no_more_images_when_all_sources_are_processed(tmp_path, monkeypatch):
    import os
    import crop_disease.workflow as workflow_module

    path = tmp_path / "already-processed.jpg"
    path.write_bytes(b"image")
    monkeypatch.setattr(workflow_module, "discover_dataset_images", lambda root=None, limit=100000: [path])
    monkeypatch.setattr(
        workflow_module, "list_processed_dataset_sources",
        lambda: {os.path.normcase(os.path.abspath(str(path)))},
    )
    result = workflow_module.run_dataset_vision_batch(root=tmp_path, limit=1, offset=0)
    assert result["images_processed"] == 0
    assert result["next_offset"] == 1
    assert result["has_more"] is False
    assert result["status"] == "already_processed"
    assert result["new_images_available"] == 0
    assert result["processed_images_available"] == 1
    assert "already have saved reports" in result["message"]



def test_default_dataset_discovery_rejects_non_object_manifest(tmp_path, monkeypatch):
    import crop_disease.workflow as workflow_module

    (tmp_path / "dataset_manifest.json").write_text("[]", encoding="utf-8")
    monkeypatch.setattr(workflow_module, "DEFAULT_IMAGE_DATASET_DIR", tmp_path)
    assert discover_dataset_images() == []


def test_dataset_batch_returns_clear_status_when_database_is_unavailable(tmp_path, monkeypatch):
    import crop_disease.workflow as workflow_module

    image = tmp_path / "leaf.jpg"
    image.write_bytes(b"image")
    monkeypatch.setattr(workflow_module, "discover_dataset_images", lambda root=None, limit=100000: [image])
    monkeypatch.setattr(
        workflow_module, "list_processed_dataset_sources",
        lambda: (_ for _ in ()).throw(RuntimeError("database offline")),
    )

    result = workflow_module.run_dataset_vision_batch(root=tmp_path, limit=1)
    assert result["status"] == "database_unavailable"
    assert result["images_processed"] == 0
    assert result["results"] == []
    assert "could not be safely checked or saved" in result["message"]
