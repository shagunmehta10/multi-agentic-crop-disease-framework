import csv
import json

from PIL import Image

from crop_disease.services.eth_wheat_provenance import (
    create_provenance_inventory,
    verify_provenance_inventory,
)


def _manifest(root):
    Image.new("RGB", (8, 6), (40, 100, 30)).save(root / "leaf.jpg")
    Image.new("L", (8, 6), 0).save(root / "mask.png")
    path = root / "manifest.csv"
    fields = [
        "sequence_id", "observation_date", "image_path", "mask_path",
        "alignment_confirmed", "mask_encoding",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            "sequence_id": "ESWW0001_1",
            "observation_date": "2025-05-01",
            "image_path": "leaf.jpg",
            "mask_path": "mask.png",
            "alignment_confirmed": "false",
            "mask_encoding": "eth_sympathique_6class_scaled_0_255",
        })
    return path


def test_inventory_hashes_manifest_and_referenced_files(tmp_path):
    manifest = _manifest(tmp_path)
    output = tmp_path / "reports" / "inventory.json"
    report = create_provenance_inventory(manifest, output, dataset_version="test-release")
    assert report["accounting"]["unique_files_hashed"] == 2
    assert report["accounting"]["invalid_file_references"] == 0
    assert len(report["manifest"]["sha256"]) == 64
    assert all(len(item["sha256"]) == 64 for item in report["files"])
    assert report["dataset"]["version"] == "test-release"
    assert output.is_file()


def test_inventory_verifies_then_detects_modified_dataset_file(tmp_path):
    manifest = _manifest(tmp_path)
    output = tmp_path / "inventory.json"
    create_provenance_inventory(manifest, output)
    verified = verify_provenance_inventory(output)
    assert verified["status"] == "verified"
    assert verified["files_checked"] == 2

    Image.new("RGB", (8, 6), (200, 10, 10)).save(tmp_path / "leaf.jpg")
    failed = verify_provenance_inventory(output)
    assert failed["status"] == "verification_failed"
    assert failed["files_invalid"] == 1


def test_inventory_records_missing_and_unsafe_references_without_hashing_them(tmp_path):
    manifest = _manifest(tmp_path)
    content = manifest.read_text(encoding="utf-8")
    content = content.replace("leaf.jpg", "../outside.jpg").replace("mask.png", "missing.png")
    manifest.write_text(content, encoding="utf-8")
    output = tmp_path / "inventory.json"
    report = create_provenance_inventory(manifest, output)
    assert report["accounting"]["invalid_file_references"] == 2
    assert report["accounting"]["unique_files_hashed"] == 0
    assert len(report["row_errors"]) == 2


def test_inventory_can_be_verified_when_saved_outside_dataset_root(tmp_path):
    manifest = _manifest(tmp_path)
    output = tmp_path / "reports" / "eth_wheat_provenance.json"
    create_provenance_inventory(manifest, output)
    report = verify_provenance_inventory(output)
    assert report["status"] == "verified"
    assert report["manifest_valid"] is True
    assert report["files_valid"] == 2


def test_verification_detects_manifest_modification(tmp_path):
    manifest = _manifest(tmp_path)
    output = tmp_path / "reports" / "inventory.json"
    create_provenance_inventory(manifest, output)
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write("\\n")
    report = verify_provenance_inventory(output)
    assert report["status"] == "verification_failed"
    assert report["manifest_valid"] is False
    assert "manifest_sha256_mismatch" in report["manifest_errors"]
