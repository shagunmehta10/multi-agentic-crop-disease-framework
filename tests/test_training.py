import pytest
from PIL import Image

from crop_disease.services.training import (
    dataset_inventory_sha256,
    validate_split_directories,
)


def _dataset(root):
    for split in ("train", "validation", "test"):
        for label in ("apple_healthy", "tomato_blight"):
            folder = root / split / label
            folder.mkdir(parents=True)
            Image.new("RGB", (5, 5), (20, 80, 30)).save(folder / "sample.jpg")
    return root


def test_validate_split_directories_returns_sorted_classes_and_counts(tmp_path):
    result = validate_split_directories(_dataset(tmp_path))
    assert result["class_names"] == ["apple_healthy", "tomato_blight"]
    assert result["totals"] == {"train": 2, "validation": 2, "test": 2}
    assert result["counts_by_split"]["train"]["apple_healthy"] == 1


def test_validate_split_directories_rejects_missing_class_in_split(tmp_path):
    root = _dataset(tmp_path)
    (root / "test" / "tomato_blight" / "sample.jpg").unlink()
    with pytest.raises(ValueError, match="empty_class_directory"):
        validate_split_directories(root)


def test_validate_split_directories_rejects_class_directory_mismatch(tmp_path):
    root = _dataset(tmp_path)
    (root / "test" / "tomato_blight" / "sample.jpg").unlink()
    (root / "test" / "tomato_blight" / "sample.jpg").parent.rmdir()
    with pytest.raises(ValueError, match="class_directory_mismatch"):
        validate_split_directories(root)


def test_inventory_hash_is_stable_and_detects_same_size_content_changes(tmp_path):
    root = _dataset(tmp_path)
    first = dataset_inventory_sha256(root)
    assert first == dataset_inventory_sha256(root)
    image_path = root / "train" / "apple_healthy" / "sample.jpg"
    original_size = image_path.stat().st_size
    image_path.write_bytes(b"x" * original_size)
    assert image_path.stat().st_size == original_size
    assert dataset_inventory_sha256(root) != first
