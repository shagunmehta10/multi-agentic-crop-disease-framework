"""Paired-image symptom-mask measurements for aligned wheat leaf sequences.

This module measures mask area only. It does not diagnose disease, infer severity,
or attribute changes to treatment. Inputs must be geometrically aligned images
and their corresponding binary symptom masks from the same leaf sequence.
"""
from __future__ import annotations

from datetime import date
from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError


def _read_image(data: bytes, *, grayscale: bool = False) -> Image.Image:
    try:
        with Image.open(BytesIO(data)) as image:
            image.load()
            return image.convert("L" if grayscale else "RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("One or more uploads are not valid image files.") from exc


def _mask_fraction(mask: Image.Image) -> tuple[int, int, float]:
    values = np.asarray(mask, dtype=np.uint8)
    foreground = values > 0
    total = int(foreground.size)
    lesion = int(np.count_nonzero(foreground))
    if total == 0:
        raise ValueError("Mask image is empty.")
    return lesion, total, lesion / total


def compare_aligned_leaf_masks(
    baseline_image: bytes,
    follow_up_image: bytes,
    baseline_mask: bytes,
    follow_up_mask: bytes,
    baseline_date: str,
    follow_up_date: str,
    sequence_id: str,
    alignment_confirmed: bool,
) -> dict:
    """Return transparent mask-area measurements for one aligned leaf sequence."""
    if not alignment_confirmed:
        raise ValueError("Geometric alignment must be confirmed before comparison.")
    if not sequence_id.strip():
        raise ValueError("A non-empty leaf sequence identifier is required.")
    try:
        first_date = date.fromisoformat(baseline_date)
        second_date = date.fromisoformat(follow_up_date)
    except (TypeError, ValueError) as exc:
        raise ValueError("Dates must use YYYY-MM-DD format.") from exc
    if second_date <= first_date:
        raise ValueError("Follow-up date must be later than baseline date.")

    base_img = _read_image(baseline_image)
    follow_img = _read_image(follow_up_image)
    base_mask = _read_image(baseline_mask, grayscale=True)
    follow_mask = _read_image(follow_up_mask, grayscale=True)

    sizes = {base_img.size, follow_img.size, base_mask.size, follow_mask.size}
    if len(sizes) != 1:
        raise ValueError("Both images and both masks must have identical aligned dimensions.")

    base_pixels, total_pixels, base_fraction = _mask_fraction(base_mask)
    follow_pixels, _, follow_fraction = _mask_fraction(follow_mask)
    base_percent = base_fraction * 100.0
    follow_percent = follow_fraction * 100.0
    delta = follow_percent - base_percent
    relative = None if base_percent == 0 else (delta / base_percent) * 100.0

    return {
        "status": "measurement_only_expert_interpretation_required",
        "sequence_id": sequence_id.strip(),
        "baseline_date": first_date.isoformat(),
        "follow_up_date": second_date.isoformat(),
        "image_dimensions": {"width": base_img.width, "height": base_img.height},
        "mask_measurements": {
            "baseline_foreground_pixels": base_pixels,
            "follow_up_foreground_pixels": follow_pixels,
            "total_pixels": total_pixels,
            "baseline_mask_area_percent": round(base_percent, 4),
            "follow_up_mask_area_percent": round(follow_percent, 4),
            "change_percentage_points": round(delta, 4),
            "relative_change_percent": None if relative is None else round(relative, 4),
        },
        "interpretation": (
            "Mask-area difference only. It is not a disease-severity score, "
            "diagnosis, treatment-effect estimate, or causal conclusion."
        ),
        "limitations": [
            "Images must be from the same leaf sequence and geometrically aligned.",
            "Mask quality and segmentation consistency directly affect measurements.",
            "Changes in mask area do not by themselves establish disease progression.",
            "A qualified plant pathologist should interpret the measurements with metadata.",
        ],
    }
