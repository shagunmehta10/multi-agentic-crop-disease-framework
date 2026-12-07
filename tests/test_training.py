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

from crop_disease.services.experiment_tracking import create_experiment_manifest


def test_experiment_manifest_has_unique_run_id_and_artifact_hashes(tmp_path):
    artifact = tmp_path / "metrics.json"
    artifact.write_text('{"accuracy": 0.5}', encoding="utf-8")
    first = create_experiment_manifest(
        task="unit_test",
        inputs={"dataset_sha256": "abc123"},
        parameters={"seed": 42},
        artifacts={"metrics": artifact},
        output_dir=tmp_path / "runs",
    )
    second = create_experiment_manifest(
        task="unit_test",
        inputs={"dataset_sha256": "abc123"},
        parameters={"seed": 42},
        artifacts={"metrics": artifact},
        output_dir=tmp_path / "runs",
    )
    assert first["run_id"] != second["run_id"]
    assert first["artifacts"]["metrics"]["sha256"]
    assert first["manifest_path"] != second["manifest_path"]
    assert (tmp_path / "runs" / first["manifest_path"]).is_file()


def test_experiment_manifest_rejects_missing_inputs_and_artifacts(tmp_path):
    with pytest.raises(ValueError, match="experiment_inputs"):
        create_experiment_manifest(
            task="unit_test", inputs={}, parameters={}, artifacts={}, output_dir=tmp_path
        )
    with pytest.raises(FileNotFoundError):
        create_experiment_manifest(
            task="unit_test", inputs={"dataset": "hash"}, parameters={},
            artifacts={"missing": tmp_path / "missing.bin"}, output_dir=tmp_path,
        )
