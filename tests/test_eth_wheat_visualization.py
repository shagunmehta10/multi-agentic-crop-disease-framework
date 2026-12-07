import csv

import numpy as np
from PIL import Image

from crop_disease.services.eth_wheat_visualization import (
    ETH_MASK_ENCODING,
    build_visual_inspection_gallery,
)


def _make_manifest(root, rows):
    path = root / "manifest.csv"
    fields = [
        "sequence_id", "observation_date", "image_path", "mask_path",
        "alignment_confirmed", "mask_encoding",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _pair(root, name, day, alignment="true"):
    image = root / f"{name}.jpg"
    mask = root / f"{name}_mask.png"
    Image.new("RGB", (16, 12), (50, 120, 40)).save(image)
    classes = np.zeros((12, 16), dtype=np.uint8)
    classes[2:6, 3:8] = 1
    classes[7:9, 9:12] = 5
    levels = np.rint(classes * (255.0 / 6.0)).astype(np.uint8)
    Image.fromarray(levels, mode="L").save(mask)
    return {
        "sequence_id": "ESWW0001_1",
        "observation_date": f"2025-05-{day:02d}",
        "image_path": image.name,
        "mask_path": mask.name,
        "alignment_confirmed": alignment,
        "mask_encoding": ETH_MASK_ENCODING,
    }


def test_gallery_renders_deterministic_three_panel_pair(tmp_path):
    rows = [_pair(tmp_path, "later", 2), _pair(tmp_path, "earlier", 1, "false")]
    manifest = _make_manifest(tmp_path, rows)
    output = tmp_path / "gallery"
    report = build_visual_inspection_gallery(manifest, output, max_pairs=1, panel_width=120, panel_height=100)
    assert report["metadata"]["valid_pairs"] == 2
    assert report["metadata"]["rendered_pairs"] == 1
    assert report["rendered_pairs"][0]["observation_date"] == "2025-05-01"
    assert report["rendered_pairs"][0]["alignment_confirmed"] is False
    image_path = output / report["rendered_pairs"][0]["file"]
    with Image.open(image_path) as image:
        assert image.size == (360, 228)
    assert (output / "visual_inspection_index.json").is_file()


def test_gallery_excludes_bad_dimensions_and_unsafe_paths(tmp_path):
    row = _pair(tmp_path, "bad", 1)
    Image.new("L", (8, 8), 0).save(tmp_path / row["mask_path"])
    unsafe = _pair(tmp_path, "unsafe", 2)
    unsafe["image_path"] = "../outside.jpg"
    report = build_visual_inspection_gallery(
        _make_manifest(tmp_path, [row, unsafe]), tmp_path / "gallery",
        panel_width=120, panel_height=100,
    )
    reasons = {item["reason"] for item in report["excluded_rows"]}
    assert "image_mask_dimensions_differ" in reasons
    assert "path_outside_manifest_directory" in reasons


def test_gallery_rejects_unexpected_mask_intensity(tmp_path):
    row = _pair(tmp_path, "ambiguous", 1)
    Image.new("L", (16, 12), 100).save(tmp_path / row["mask_path"])
    report = build_visual_inspection_gallery(
        _make_manifest(tmp_path, [row]), tmp_path / "gallery",
        panel_width=120, panel_height=100,
    )
    assert report["metadata"]["excluded_rows"] == 1
    assert report["excluded_rows"][0]["reason"] == "mask_values_far_from_expected_class_levels"
