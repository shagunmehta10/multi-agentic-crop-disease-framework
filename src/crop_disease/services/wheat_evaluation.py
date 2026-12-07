"""Manifest-driven validation and paired-mask evaluation for wheat sequences.

The manifest is an explicit adapter layer; it does not assume undocumented
column names or metadata structure in the source dataset.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from datetime import date
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from crop_disease.services.progression import compare_aligned_leaf_masks

REQUIRED_COLUMNS = {
    "sequence_id", "observation_date", "image_path", "mask_path",
    "alignment_confirmed",
}


def _read_dimensions(path: Path, *, binary_mask: bool = False) -> tuple[int, int]:
    try:
        with Image.open(path) as source:
            source.load()
            if binary_mask:
                values = set(source.convert("L").getdata())
                if not values.issubset({0, 255}):
                    raise ValueError("mask_not_binary_0_255")
            return source.size
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("unreadable_image_or_mask") from exc


def _load_row(row: dict, manifest_dir: Path, row_number: int) -> dict:
    sequence_id = (row.get("sequence_id") or "").strip()
    if not sequence_id:
        raise ValueError("missing_sequence_id")

    raw_date = (row.get("observation_date") or "").strip()
    try:
        observed = date.fromisoformat(raw_date)
    except ValueError as exc:
        raise ValueError("invalid_observation_date_expected_YYYY_MM_DD") from exc
    if observed.isoformat() != raw_date:
        raise ValueError("invalid_observation_date_expected_YYYY_MM_DD")

    confirmed = (row.get("alignment_confirmed") or "").strip().lower()
    if confirmed not in {"true", "false"}:
        raise ValueError("alignment_confirmed_must_be_true_or_false")
    if confirmed != "true":
        raise ValueError("alignment_not_confirmed")

    image_value = (row.get("image_path") or "").strip()
    mask_value = (row.get("mask_path") or "").strip()
    if not image_value or not mask_value:
        raise ValueError("missing_image_or_mask_path")

    image_path = (manifest_dir / image_value).resolve()
    mask_path = (manifest_dir / mask_value).resolve()
    if not image_path.is_relative_to(manifest_dir) or not mask_path.is_relative_to(manifest_dir):
        raise ValueError("path_outside_manifest_directory")
    if not image_path.is_file() or not mask_path.is_file():
        raise ValueError("image_or_mask_file_missing")

    image_size = _read_dimensions(image_path)
    mask_size = _read_dimensions(mask_path, binary_mask=True)
    if image_size != mask_size:
        raise ValueError("image_mask_dimensions_differ")

    return {
        "row_number": row_number,
        "sequence_id": sequence_id,
        "observation_date": observed,
        "image_path": image_path,
        "mask_path": mask_path,
        "dimensions": image_size,
    }


def evaluate_wheat_manifest(manifest_path: str | Path) -> dict:
    """Validate a CSV manifest and compare adjacent observations per sequence."""
    path = Path(manifest_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = set(reader.fieldnames or [])
        missing = sorted(REQUIRED_COLUMNS - headers)
        if missing:
            raise ValueError(f"Manifest is missing required columns: {', '.join(missing)}")
        raw_rows = list(reader)

    valid_by_sequence = defaultdict(list)
    excluded_rows = []
    for row_number, row in enumerate(raw_rows, start=2):
        try:
            record = _load_row(row, path.parent, row_number)
            valid_by_sequence[record["sequence_id"]].append(record)
        except ValueError as exc:
            excluded_rows.append({"row": row_number, "reason": str(exc)})

    comparisons = []
    excluded_sequences = []
    for sequence_id in sorted(valid_by_sequence):
        records = sorted(
            valid_by_sequence[sequence_id],
            key=lambda item: (item["observation_date"], item["row_number"]),
        )
        dates = [item["observation_date"] for item in records]
        if len(dates) != len(set(dates)):
            excluded_sequences.append({
                "sequence_id": sequence_id,
                "reason": "duplicate_observation_date_within_sequence",
            })
            continue
        if len(records) < 2:
            excluded_sequences.append({
                "sequence_id": sequence_id,
                "reason": "fewer_than_two_valid_observations",
            })
            continue

        for baseline, follow_up in zip(records, records[1:]):
            if baseline["dimensions"] != follow_up["dimensions"]:
                excluded_sequences.append({
                    "sequence_id": sequence_id,
                    "reason": "dimensions_differ_between_adjacent_observations",
                    "baseline_row": baseline["row_number"],
                    "follow_up_row": follow_up["row_number"],
                })
                continue
            result = compare_aligned_leaf_masks(
                baseline_image=baseline["image_path"].read_bytes(),
                follow_up_image=follow_up["image_path"].read_bytes(),
                baseline_mask=baseline["mask_path"].read_bytes(),
                follow_up_mask=follow_up["mask_path"].read_bytes(),
                baseline_date=baseline["observation_date"].isoformat(),
                follow_up_date=follow_up["observation_date"].isoformat(),
                sequence_id=sequence_id,
                alignment_confirmed=True,
            )
            comparisons.append({
                "sequence_id": sequence_id,
                "baseline_row": baseline["row_number"],
                "follow_up_row": follow_up["row_number"],
                "measurement": result,
            })

    return {
        "status": "evaluation_completed_with_exclusions" if excluded_rows or excluded_sequences else "evaluation_completed",
        "manifest": path.name,
        "metadata": {
            "input_rows": len(raw_rows),
            "valid_observations": sum(len(items) for items in valid_by_sequence.values()),
            "excluded_rows": len(excluded_rows),
            "sequences_with_valid_observations": len(valid_by_sequence),
            "excluded_sequences": len(excluded_sequences),
            "paired_comparisons": len(comparisons),
        },
        "comparisons": comparisons,
        "excluded_rows": excluded_rows,
        "excluded_sequences": excluded_sequences,
        "limitations": [
            "Alignment confirmation is supplied by the dataset curator and is not independently verified.",
            "The workflow validates metadata, file readability, dimensions, and binary mask encoding; it does not validate segmentation quality.",
            "Mask-area differences are measurements only, not validated disease severity, disease progression, or treatment effectiveness.",
            "Only adjacent dated observations within the same sequence are compared.",
        ],
    }
