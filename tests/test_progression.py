from io import BytesIO

import pytest
from PIL import Image

from crop_disease.services.progression import compare_aligned_leaf_masks


def png(mode, color, size=(20, 20)):
    output = BytesIO()
    Image.new(mode, size, color).save(output, format="PNG")
    return output.getvalue()


def mask_with_foreground(foreground_pixels, size=(20, 20)):
    image = Image.new("L", size, 0)
    pixels = image.load()
    for index in range(foreground_pixels):
        pixels[index % size[0], index // size[0]] = 255
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def compare(**overrides):
    values = {
        "baseline_image": png("RGB", (20, 100, 20)),
        "follow_up_image": png("RGB", (20, 100, 20)),
        "baseline_mask": mask_with_foreground(20),
        "follow_up_mask": mask_with_foreground(40),
        "baseline_date": "2026-12-01",
        "follow_up_date": "2026-12-05",
        "sequence_id": "wheat-leaf-001",
        "alignment_confirmed": True,
    }
    values.update(overrides)
    return compare_aligned_leaf_masks(**values)


def test_reports_mask_area_change_without_claiming_severity():
    result = compare()
    measurements = result["mask_measurements"]
    assert result["status"] == "measurement_only_expert_interpretation_required"
    assert measurements["baseline_mask_area_percent"] == 5.0
    assert measurements["follow_up_mask_area_percent"] == 10.0
    assert measurements["change_percentage_points"] == 5.0
    assert "not a disease-severity score" in result["interpretation"]


def test_requires_explicit_alignment_confirmation():
    with pytest.raises(ValueError, match="alignment"):
        compare(alignment_confirmed=False)


def test_rejects_different_image_or_mask_dimensions():
    with pytest.raises(ValueError, match="identical aligned dimensions"):
        compare(follow_up_mask=mask_with_foreground(10, size=(10, 10)))


def test_rejects_non_chronological_dates():
    with pytest.raises(ValueError, match="later"):
        compare(follow_up_date="2026-12-01")


def test_rejects_missing_sequence_id():
    with pytest.raises(ValueError, match="sequence"):
        compare(sequence_id="  ")


def test_zero_baseline_mask_has_no_relative_percentage():
    result = compare(baseline_mask=mask_with_foreground(0))
    assert result["mask_measurements"]["relative_change_percent"] is None
