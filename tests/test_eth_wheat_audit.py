import csv

import numpy as np
from PIL import Image

from crop_disease.services.eth_wheat_audit import (
    ETH_MASK_ENCODING,
    audit_eth_manifest,
)


def _write_pair(root, name, day, sequence="ESWW0001_1", intensities=None):
    image = root / f"{name}.jpg"
    mask = root / f"{name}_mask.png"
    Image.new("RGB", (4, 4), (30, 120, 30)).save(image)
    values = np.zeros((4, 4), dtype=np.uint8) if intensities is None else np.asarray(intensities, dtype=np.uint8).reshape(4, 4)
    Image.fromarray(values, mode="L").save(mask)
    return {
        "sequence_id": sequence,
        "observation_date": f"2023-05-{day:02d}",
        "image_path": image.name,
        "mask_path": mask.name,
        "alignment_confirmed": "true",
        "mask_encoding": ETH_MASK_ENCODING,
    }


def _manifest(root, rows):
    path = root / "manifest.csv"
    fields = ["sequence_id", "observation_date", "image_path", "mask_path", "alignment_confirmed", "mask_encoding"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_audit_reports_real_pair_structure_and_mask_class_histogram(tmp_path):
    values = [0] * 12 + [43] * 4
    rows = [_write_pair(tmp_path, "first", 1, intensities=values), _write_pair(tmp_path, "second", 2, intensities=values)]
    report = audit_eth_manifest(_manifest(tmp_path, rows))
    assert report["metadata"]["valid_image_mask_pairs"] == 2
    assert report["metadata"]["sequences_with_two_or_more_observations"] == 1
    assert report["metadata"]["total_mask_pixels"] == 32
    assert report["nearest_class_pixel_histogram"]["1"] == 8
    assert report["metadata"]["dimension_groups"] == {"4x4": 2}


def test_audit_excludes_missing_files_and_unsafe_paths(tmp_path):
    row = _write_pair(tmp_path, "first", 1)
    row["mask_path"] = "../outside.png"
    report = audit_eth_manifest(_manifest(tmp_path, [row]))
    assert report["metadata"]["valid_image_mask_pairs"] == 0
    assert report["excluded_rows"][0]["reason"] == "path_outside_manifest_directory"


def test_audit_rejects_non_eth_encoding(tmp_path):
    row = _write_pair(tmp_path, "first", 1)
    row["mask_encoding"] = "binary_0_255"
    report = audit_eth_manifest(_manifest(tmp_path, [row]))
    assert report["excluded_rows"][0]["reason"] == "unexpected_mask_encoding:binary_0_255"


def test_audit_reports_unconfirmed_alignment_and_off_level_intensity(tmp_path):
    row = _write_pair(tmp_path, "first", 1, intensities=[0] * 15 + [100])
    row["alignment_confirmed"] = "false"
    report = audit_eth_manifest(_manifest(tmp_path, [row]))
    assert report["metadata"]["alignment_unconfirmed_rows"] == 1
    assert report["metadata"]["alignment_confirmed_rows"] == 0
    assert report["metadata"]["mask_pixels_not_within_3_intensity_levels_of_expected_class_value"] == 1
    assert report["status"] == "audit_completed"
