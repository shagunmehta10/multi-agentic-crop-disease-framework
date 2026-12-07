import csv
from pathlib import Path

from crop_disease.services.eth_wheat_manifest import (
    build_manifest,
    observation_date_from_path,
    sequence_id_from_filename,
)


def test_sequence_id_matches_upstream_filename_grouping_rule():
    assert sequence_id_from_filename(Path("frame_a_ESWW001_2_capture.JPG")) == "ESWW001_2"


def test_sequence_id_rejects_unrecognized_filename():
    try:
        sequence_id_from_filename(Path("leaf_image.JPG"))
    except ValueError as exc:
        assert "filename" in str(exc)
    else:
        raise AssertionError("Expected invalid filename to be rejected")


def test_observation_date_comes_from_documented_year_date_folders(tmp_path):
    image = tmp_path / "2023" / "20230525" / "frame_a_ESWW001_2_capture.JPG"
    image.parent.mkdir(parents=True)
    assert observation_date_from_path(image) == "2023-05-25"


def test_build_manifest_requires_exact_stem_mask_and_explicit_alignment_attestation(tmp_path):
    raw = tmp_path / "raw"
    masks = tmp_path / "aligned"
    image = raw / "2023" / "20230525" / "frame_a_ESWW001_2_capture.JPG"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"fixture")
    masks.mkdir()
    (masks / "frame_a_ESWW001_2_capture.png").write_bytes(b"mask fixture")
    output = tmp_path / "manifest.csv"

    report = build_manifest(raw, masks, output, alignment_confirmed=False)
    assert report["matched_observations"] == 1
    with output.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["sequence_id"] == "ESWW001_2"
    assert row["observation_date"] == "2023-05-25"
    assert row["alignment_confirmed"] == "false"
    assert output.with_suffix(".inventory.json").is_file()


def test_duplicate_mask_stems_are_excluded_as_ambiguous(tmp_path):
    raw = tmp_path / "raw"
    masks = tmp_path / "aligned"
    image = raw / "2023" / "20230525" / "frame_a_ESWW001_2_capture.JPG"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"fixture")
    (masks / "one").mkdir(parents=True)
    (masks / "two").mkdir(parents=True)
    (masks / "one" / "frame_a_ESWW001_2_capture.png").write_bytes(b"1")
    (masks / "two" / "frame_a_ESWW001_2_capture.png").write_bytes(b"2")

    report = build_manifest(raw, masks, tmp_path / "manifest.csv", alignment_confirmed=True)
    assert report["matched_observations"] == 0
    assert report["exclusions"][0]["reason"] == "multiple_aligned_masks_match_image_stem"
