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
