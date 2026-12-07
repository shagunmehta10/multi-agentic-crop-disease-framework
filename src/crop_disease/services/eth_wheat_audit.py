"""Audit real ETH wheat manifest files before progression evaluation.

This is a provenance/structure audit, not a disease-severity or model-quality
validation. It reports image/mask readability, dimensions, sequence/date
structure, and observed mask intensity levels without changing source files.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

ETH_MASK_ENCODING = "eth_sympathique_6class_scaled_0_255"
EXPECTED_LEVELS = np.rint(np.arange(7) * (255.0 / 6.0)).astype(np.uint8)


def audit_eth_manifest(manifest_path: str | Path, sample_limit: int = 12) -> dict:
    manifest = Path(manifest_path).resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest}")

    with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sequence_id", "observation_date", "image_path", "mask_path", "alignment_confirmed", "mask_encoding"}
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"ETH audit requires manifest columns: {', '.join(missing)}")
        rows = list(reader)

    sequence_dates: dict[str, list[str]] = defaultdict(list)
    exclusions = []
    encodings = Counter()
    dimensions = Counter()
    class_pixels = Counter()
    observed_intensities = Counter()
    total_pixels = 0
    aligned_attestations = 0
    unconfirmed_rows = 0
    invalid_alignment_values = 0
    off_level_pixels = 0
    samples = []

    for line_number, row in enumerate(rows, start=2):
        try:
            sequence_id = (row.get("sequence_id") or "").strip()
            if not sequence_id:
                raise ValueError("missing_sequence_id")
            observed = date.fromisoformat((row.get("observation_date") or "").strip())
            image_path = (manifest.parent / (row.get("image_path") or "")).resolve()
            mask_path = (manifest.parent / (row.get("mask_path") or "")).resolve()
            if not image_path.is_relative_to(manifest.parent) or not mask_path.is_relative_to(manifest.parent):
                raise ValueError("path_outside_manifest_directory")
            if not image_path.is_file() or not mask_path.is_file():
                raise ValueError("image_or_mask_file_missing")
            encoding = (row.get("mask_encoding") or "").strip()
            if encoding != ETH_MASK_ENCODING:
                raise ValueError(f"unexpected_mask_encoding:{encoding or 'missing'}")
            with Image.open(image_path) as image:
                image.load()
                image_size = image.size
            with Image.open(mask_path) as mask:
                mask.load()
                mask_values = np.asarray(mask.convert("L"), dtype=np.uint8)
                mask_size = mask.size
            if image_size != mask_size:
                raise ValueError("image_mask_dimensions_differ")
            if mask_values.size == 0:
                raise ValueError("empty_mask")
            vals, counts = np.unique(mask_values, return_counts=True)
            nearest_levels = EXPECTED_LEVELS[
                np.abs(mask_values[..., None].astype(np.int16) - EXPECTED_LEVELS.astype(np.int16)).argmin(axis=-1)
            ]
            off_level_pixels += int(np.count_nonzero(np.abs(mask_values.astype(np.int16) - nearest_levels.astype(np.int16)) > 3))
            for value, count in zip(vals.tolist(), counts.tolist()):
                observed_intensities[str(value)] += count
            # Nearest class-level mapping is reported, not silently written back.
            class_ids = np.rint(mask_values.astype(np.float32) / (255.0 / 6.0)).astype(np.uint8)
            for class_id, count in zip(*np.unique(class_ids, return_counts=True)):
                class_pixels[str(int(class_id))] += int(count)
            total_pixels += int(mask_values.size)
            dimensions[f"{image_size[0]}x{image_size[1]}"] += 1
            encodings[encoding] += 1
            alignment_value = (row.get("alignment_confirmed") or "").strip().lower()
            if alignment_value == "true":
                aligned_attestations += 1
            elif alignment_value == "false":
                unconfirmed_rows += 1
            else:
                invalid_alignment_values += 1
            sequence_dates[sequence_id].append(observed.isoformat())
            if len(samples) < sample_limit:
                samples.append({
                    "sequence_id": sequence_id,
                    "date": observed.isoformat(),
                    "image": image_path.relative_to(manifest.parent).as_posix(),
                    "mask": mask_path.relative_to(manifest.parent).as_posix(),
                    "dimensions": list(image_size),
                    "unique_mask_intensities": [int(value) for value in vals.tolist()],
                })
        except (ValueError, UnidentifiedImageError, OSError) as exc:
            exclusions.append({"row": line_number, "reason": str(exc)})

    duplicate_date_sequences = []
    sequences_with_pairs = 0
    for sequence_id, dates in sorted(sequence_dates.items()):
        if len(dates) != len(set(dates)):
            duplicate_date_sequences.append(sequence_id)
        elif len(dates) >= 2:
            sequences_with_pairs += 1

    valid = len(rows) - len(exclusions)
    return {
        "status": "audit_completed_with_exclusions" if exclusions else "audit_completed",
        "manifest": manifest.name,
        "metadata": {
            "input_rows": len(rows),
            "valid_image_mask_pairs": valid,
            "excluded_rows": len(exclusions),
            "unique_sequences": len(sequence_dates),
            "sequences_with_two_or_more_observations": sequences_with_pairs,
            "sequences_with_duplicate_dates": len(duplicate_date_sequences),
            "alignment_confirmed_rows": aligned_attestations,
            "alignment_unconfirmed_rows": unconfirmed_rows,
            "invalid_alignment_values": invalid_alignment_values,
            "mask_pixels_not_within_3_intensity_levels_of_expected_class_value": off_level_pixels,
            "dimension_groups": dict(dimensions),
            "mask_encodings": dict(encodings),
            "total_mask_pixels": total_pixels,
        },
        "mask_intensity_histogram": dict(sorted(observed_intensities.items(), key=lambda item: int(item[0]))),
        "nearest_class_pixel_histogram": dict(sorted(class_pixels.items(), key=lambda item: int(item[0]))),
        "duplicate_date_sequences": duplicate_date_sequences,
        "excluded_rows": exclusions,
        "sample_pairs": samples,
        "limitations": [
            "Nearest class IDs are descriptive diagnostics; this audit does not alter masks or prove their class semantics.",
            "Intensity values not near expected 0-6 levels may result from interpolation or a different encoding; inspect the histogram and representative masks before evaluation.",
            "Matching dimensions and metadata do not independently prove geometric registration quality or mask provenance.",
            "No disease-severity score, biological progression, or treatment-effectiveness conclusion is produced.",
        ],
    }
