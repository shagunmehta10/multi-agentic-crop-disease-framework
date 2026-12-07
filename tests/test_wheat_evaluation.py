from io import BytesIO
import csv
import json

from PIL import Image

from crop_disease.services.wheat_evaluation import evaluate_wheat_manifest


def _png(path, mode, color, size=(8, 8)):
    image = Image.new(mode, size, color)
    image.save(path, format="PNG")


def _manifest(tmp_path, rows):
    path = tmp_path / "wheat_manifest.csv"
    fields = ["sequence_id", "observation_date", "image_path", "mask_path", "alignment_confirmed", "mask_encoding"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _observation(tmp_path, name, day, foreground=8, confirmed="true"):
    image_path = tmp_path / f"{name}.png"
    mask_path = tmp_path / f"{name}_mask.png"
    _png(image_path, "RGB", (20, 100, 20))
    mask = Image.new("L", (8, 8), 0)
    for index in range(foreground):
        mask.putpixel((index % 8, index // 8), 255)
    mask.save(mask_path)
    return {
        "sequence_id": "wheat-01",
        "observation_date": f"2026-12-{day:02d}",
        "image_path": image_path.name,
        "mask_path": mask_path.name,
        "alignment_confirmed": confirmed,
    }


def test_evaluates_adjacent_observations_and_reports_mask_measurements(tmp_path):
    rows = [
        _observation(tmp_path, "base", 1, foreground=8),
        _observation(tmp_path, "follow", 4, foreground=16),
        _observation(tmp_path, "last", 8, foreground=24),
    ]
    result = evaluate_wheat_manifest(_manifest(tmp_path, rows))
    assert result["metadata"]["paired_comparisons"] == 2
    assert result["comparisons"][0]["measurement"]["mask_measurements"]["change_percentage_points"] == 12.5
    assert result["comparisons"][1]["baseline_row"] == 3
    assert "not validated disease severity" in " ".join(result["limitations"])


def test_excludes_unconfirmed_and_missing_files_with_reasons(tmp_path):
    good = _observation(tmp_path, "good", 1)
    unconfirmed = _observation(tmp_path, "unconfirmed", 4, confirmed="false")
    missing = _observation(tmp_path, "missing", 8)
    missing["image_path"] = "does-not-exist.png"
    result = evaluate_wheat_manifest(_manifest(tmp_path, [good, unconfirmed, missing]))
    reasons = {item["reason"] for item in result["excluded_rows"]}
    assert "alignment_not_confirmed" in reasons
    assert "image_or_mask_file_missing" in reasons
    assert result["metadata"]["paired_comparisons"] == 0


def test_rejects_non_binary_masks(tmp_path):
    row = _observation(tmp_path, "badmask", 1)
    mask = Image.new("L", (8, 8), 0)
    mask.putpixel((0, 0), 127)
    mask.save(tmp_path / row["mask_path"])
    result = evaluate_wheat_manifest(_manifest(tmp_path, [row]))
    assert result["excluded_rows"][0]["reason"] == "mask_not_binary_0_255"


def test_excludes_sequence_with_duplicate_dates(tmp_path):
    rows = [
        _observation(tmp_path, "one", 1),
        _observation(tmp_path, "two", 1),
    ]
    result = evaluate_wheat_manifest(_manifest(tmp_path, rows))
    assert result["metadata"]["paired_comparisons"] == 0
    assert result["excluded_sequences"][0]["reason"] == "duplicate_observation_date_within_sequence"


def test_requires_explicit_manifest_schema(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("sequence_id,observation_date\na,2026-12-01\n", encoding="utf-8")
    try:
        evaluate_wheat_manifest(path)
    except ValueError as exc:
        assert "missing required columns" in str(exc)
    else:
        raise AssertionError("Expected missing manifest columns to fail")


def test_rejects_path_escape_outside_manifest_directory(tmp_path):
    outside = tmp_path.parent / "outside.png"
    _png(outside, "RGB", (1, 2, 3))
    row = {
        "sequence_id": "wheat-escape",
        "observation_date": "2026-12-01",
        "image_path": "../outside.png",
        "mask_path": "../outside.png",
        "alignment_confirmed": "true",
    }
    result = evaluate_wheat_manifest(_manifest(tmp_path, [row]))
    assert result["excluded_rows"][0]["reason"] == "path_outside_manifest_directory"


def test_excludes_adjacent_pair_when_observation_dimensions_differ(tmp_path):
    first = _observation(tmp_path, "small", 1)
    second = _observation(tmp_path, "large", 4)
    _png(tmp_path / second["image_path"], "RGB", (20, 100, 20), size=(10, 10))
    mask = Image.new("L", (10, 10), 0)
    mask.putpixel((0, 0), 255)
    mask.save(tmp_path / second["mask_path"])
    result = evaluate_wheat_manifest(_manifest(tmp_path, [first, second]))
    assert result["metadata"]["paired_comparisons"] == 0
    assert result["excluded_sequences"][0]["reason"] == "dimensions_differ_between_adjacent_observations"


def test_eth_six_class_mask_counts_segmentation_classes_and_excludes_point_classes(tmp_path):
    import numpy as np
    from PIL import Image
    from crop_disease.services.wheat_evaluation import (
        ETH_MASK_ENCODING,
        _normalize_mask,
    )
    from io import BytesIO

    levels = np.rint(np.arange(7) * (255.0 / 6.0)).astype(np.uint8)
    source = Image.fromarray(levels.reshape(1, 7), mode="L")
    path = tmp_path / "eth_mask.png"
    source.save(path)
    normalized = Image.open(BytesIO(_normalize_mask(path, ETH_MASK_ENCODING)))
    values = np.asarray(normalized)
    assert values.tolist() == [[0, 255, 255, 255, 255, 0, 0]]


def test_manifest_evaluation_uses_declared_eth_mask_encoding(tmp_path):
    import numpy as np
    from PIL import Image

    base = _observation(tmp_path, "eth-base", 1)
    follow = _observation(tmp_path, "eth-follow", 4)
    for row, classes in ((base, [0] * 56 + [1] * 8), (follow, [0] * 48 + [1] * 16)):
        row["mask_encoding"] = "eth_sympathique_6class_scaled_0_255"
        mask = np.asarray(classes, dtype=np.float32).reshape(8, 8)
        encoded = np.rint(mask * (255.0 / 6.0)).astype(np.uint8)
        Image.fromarray(encoded, mode="L").save(tmp_path / row["mask_path"])
    result = evaluate_wheat_manifest(_manifest(tmp_path, [base, follow]))
    assert result["metadata"]["paired_comparisons"] == 1
    measurements = result["comparisons"][0]["measurement"]["mask_measurements"]
    assert measurements["baseline_mask_area_percent"] == 12.5
    assert measurements["follow_up_mask_area_percent"] == 25.0


def test_eth_mask_rejects_intensities_far_from_expected_class_levels(tmp_path):
    import numpy as np
    from PIL import Image
    from crop_disease.services.wheat_evaluation import (
        ETH_MASK_ENCODING,
        _normalize_mask,
    )

    path = tmp_path / "ambiguous_eth_mask.png"
    Image.fromarray(np.full((2, 2), 100, dtype=np.uint8), mode="L").save(path)
    try:
        _normalize_mask(path, ETH_MASK_ENCODING)
    except ValueError as exc:
        assert "far_from_expected_class_levels" in str(exc)
    else:
        raise AssertionError("Expected ambiguous class intensity to be rejected")


def test_report_contains_reproducibility_and_descriptive_sequence_summary(tmp_path):
    rows = [
        _observation(tmp_path, "summary-base", 1, foreground=8),
        _observation(tmp_path, "summary-follow", 4, foreground=16),
        _observation(tmp_path, "summary-last", 8, foreground=24),
    ]
    result = evaluate_wheat_manifest(_manifest(tmp_path, rows))
    assert len(result["reproducibility"]["manifest_sha256"]) == 64
    assert result["reproducibility"]["report_schema_version"] == "1.0"
    summary = result["summary"]
    assert summary["all_pairs"]["change_percentage_points"]["count"] == 2
    assert summary["all_pairs"]["change_percentage_points"]["mean"] == 12.5
    assert summary["per_sequence"][0]["sequence_id"] == "wheat-01"
    assert summary["per_sequence"][0]["paired_comparisons"] == 2
    assert result["comparisons"][0]["days_between_observations"] == 3
    assert "not independent samples" in summary["aggregation_note"]


def test_empty_evaluation_has_null_descriptive_statistics(tmp_path):
    row = _observation(tmp_path, "only-one", 1)
    result = evaluate_wheat_manifest(_manifest(tmp_path, [row]))
    stats = result["summary"]["all_pairs"]["change_percentage_points"]
    assert stats == {
        "count": 0, "mean": None, "median": None,
        "sample_std_dev": None, "min": None, "max": None,
    }


def test_summary_statistics_exclude_undefined_relative_change(tmp_path):
    from io import BytesIO
    import numpy as np
    from PIL import Image

    first = _observation(tmp_path, "zero-base", 1, foreground=0)
    second = _observation(tmp_path, "zero-follow", 4, foreground=8)
    result = evaluate_wheat_manifest(_manifest(tmp_path, [first, second]))
    summary = result["summary"]["all_pairs"]
    assert summary["relative_change_percent"]["count"] == 0
    assert summary["relative_change_undefined_zero_baseline_pairs"] == 1
    assert summary["change_percentage_points"]["mean"] == 12.5


def test_report_manifest_hash_changes_when_manifest_content_changes(tmp_path):
    first = _observation(tmp_path, "hash-base", 1)
    second = _observation(tmp_path, "hash-follow", 4)
    manifest = _manifest(tmp_path, [first, second])
    before = evaluate_wheat_manifest(manifest)["reproducibility"]["manifest_sha256"]
    with manifest.open("a", encoding="utf-8") as stream:
        stream.write("\\n")
    after = evaluate_wheat_manifest(manifest)["reproducibility"]["manifest_sha256"]
    assert before != after


def test_markdown_report_contains_accounting_summary_and_limitations(tmp_path):
    from scripts.evaluate_wheat_sequences import render_markdown_report

    rows = [
        _observation(tmp_path, "md-base", 1, foreground=8),
        _observation(tmp_path, "md-follow", 4, foreground=16),
    ]
    report = evaluate_wheat_manifest(_manifest(tmp_path, rows))
    markdown = render_markdown_report(report)
    assert "# Wheat sequence mask-area evaluation" in markdown
    assert "Manifest SHA-256" in markdown
    assert "Adjacent paired comparisons" in markdown
    assert "Per-sequence results" in markdown
    assert "not a validated disease-severity score" in markdown
