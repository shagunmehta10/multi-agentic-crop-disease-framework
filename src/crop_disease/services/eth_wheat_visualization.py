"""Create human-reviewable visual evidence for ETH wheat image/mask pairs.

The output is an inspection aid only. It does not certify registration,
segmentation quality, biological progression, or treatment effectiveness.
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

ETH_MASK_ENCODING = "eth_sympathique_6class_scaled_0_255"
LEVELS = np.rint(np.arange(7) * (255.0 / 6.0)).astype(np.float32)
CLASS_COLORS = {
    1: (40, 190, 90),
    2: (40, 130, 230),
    3: (245, 180, 40),
    4: (210, 70, 190),
    5: (255, 70, 70),
    6: (245, 245, 245),
}


def _decode_classes(mask_path: Path) -> np.ndarray:
    try:
        with Image.open(mask_path) as source:
            source.load()
            values = np.asarray(source.convert("L"), dtype=np.float32)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("unreadable_mask") from exc
    distances = np.abs(values[..., None] - LEVELS)
    nearest = distances.argmin(axis=-1).astype(np.uint8)
    if np.any(distances.min(axis=-1) > 3):
        raise ValueError("mask_values_far_from_expected_class_levels")
    return nearest


def _fit(image: Image.Image, width: int, height: int) -> Image.Image:
    preview = image.copy()
    preview.thumbnail((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), (245, 245, 245))
    canvas.paste(preview, ((width - preview.width) // 2, (height - preview.height) // 2))
    return canvas


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    return cleaned[:80] or "sequence"


def _load_manifest_rows(manifest: Path) -> tuple[list[dict], list[dict]]:
    with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {
            "sequence_id", "observation_date", "image_path", "mask_path",
            "alignment_confirmed", "mask_encoding",
        }
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"Manifest is missing columns: {', '.join(missing)}")
        rows = list(reader)

    valid = []
    excluded = []
    root = manifest.parent.resolve()
    for line, row in enumerate(rows, start=2):
        try:
            sequence = (row.get("sequence_id") or "").strip()
            if not sequence:
                raise ValueError("missing_sequence_id")
            raw_date = (row.get("observation_date") or "").strip()
            observed = date.fromisoformat(raw_date)
            if observed.isoformat() != raw_date:
                raise ValueError("invalid_observation_date")
            encoding = (row.get("mask_encoding") or "").strip()
            if encoding != ETH_MASK_ENCODING:
                raise ValueError(f"unsupported_mask_encoding:{encoding or 'missing'}")
            image_path = (root / (row.get("image_path") or "")).resolve()
            mask_path = (root / (row.get("mask_path") or "")).resolve()
            if not image_path.is_relative_to(root) or not mask_path.is_relative_to(root):
                raise ValueError("path_outside_manifest_directory")
            if not image_path.is_file() or not mask_path.is_file():
                raise ValueError("image_or_mask_file_missing")
            with Image.open(image_path) as image:
                image.load()
                image_size = image.size
            classes = _decode_classes(mask_path)
            with Image.open(mask_path) as mask:
                mask_size = mask.size
            if image_size != mask_size or classes.shape[::-1] != image_size:
                raise ValueError("image_mask_dimensions_differ")
            alignment = (row.get("alignment_confirmed") or "").strip().lower()
            if alignment not in {"true", "false"}:
                raise ValueError("alignment_confirmed_must_be_true_or_false")
            valid.append({
                "row": line,
                "sequence_id": sequence,
                "observation_date": raw_date,
                "image_path": image_path,
                "mask_path": mask_path,
                "alignment_confirmed": alignment == "true",
                "dimensions": list(image_size),
            })
        except (ValueError, UnidentifiedImageError, OSError) as exc:
            excluded.append({"row": line, "reason": str(exc)})
    return valid, excluded


def build_visual_inspection_gallery(
    manifest_path: str | Path,
    output_dir: str | Path,
    max_pairs: int = 24,
    panel_width: int = 480,
    panel_height: int = 360,
) -> dict:
    """Render original, class map, and overlay panels for deterministic sample pairs."""
    if max_pairs < 1:
        raise ValueError("max_pairs_must_be_at_least_one")
    if panel_width < 100 or panel_height < 100:
        raise ValueError("panel_dimensions_must_be_at_least_100_pixels")

    manifest = Path(manifest_path).resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest}")
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    valid, excluded = _load_manifest_rows(manifest)
    valid.sort(key=lambda item: (item["sequence_id"], item["observation_date"], item["row"]))
    selected = valid[:max_pairs]
    entries = []

    for index, record in enumerate(selected, start=1):
        with Image.open(record["image_path"]) as source:
            original = source.convert("RGB")
        classes = _decode_classes(record["mask_path"])

        color_map = np.zeros((*classes.shape, 3), dtype=np.uint8)
        for class_id, color in CLASS_COLORS.items():
            color_map[classes == class_id] = color
        color_image = Image.fromarray(color_map, mode="RGB")

        overlay = original.copy()
        overlay_pixels = np.asarray(overlay).copy()
        foreground = classes > 0
        color_pixels = color_map
        overlay_pixels[foreground] = (
            0.55 * overlay_pixels[foreground] + 0.45 * color_pixels[foreground]
        ).astype(np.uint8)
        overlay_image = Image.fromarray(overlay_pixels, mode="RGB")

        panels = [
            ("Original leaf image", _fit(original, panel_width, panel_height)),
            ("Mask classes (1-6)", _fit(color_image, panel_width, panel_height)),
            ("Overlay", _fit(overlay_image, panel_width, panel_height)),
        ]
        header_height = 52
        legend_height = 76
        canvas = Image.new(
            "RGB",
            (panel_width * 3, panel_height + header_height + legend_height),
            "white",
        )
        draw = ImageDraw.Draw(canvas)
        heading = f"{record['sequence_id']} | {record['observation_date']}"
        draw.text((12, 10), heading, fill="black")
        alignment_text = "Curator alignment attested" if record["alignment_confirmed"] else "Alignment NOT confirmed"
        draw.text((12, 30), alignment_text, fill=(20, 120, 40) if record["alignment_confirmed"] else (190, 40, 40))
        for panel_index, (label, panel) in enumerate(panels):
            x = panel_index * panel_width
            draw.text((x + 8, header_height - 18), label, fill="black")
            canvas.paste(panel, (x, header_height))
        legend_y = header_height + panel_height + 8
        x = 10
        for class_id, color in CLASS_COLORS.items():
            draw.rectangle((x, legend_y, x + 14, legend_y + 14), fill=color)
            draw.text((x + 19, legend_y), f"Class {class_id}", fill="black")
            x += 105
        draw.text((10, legend_y + 28), "Class colors are identifiers only; consult upstream class definitions.", fill="black")

        filename = f"{index:03d}_{_safe_name(record['sequence_id'])}_{record['observation_date']}.png"
        canvas.save(output / filename, format="PNG")
        entries.append({
            "file": filename,
            "sequence_id": record["sequence_id"],
            "observation_date": record["observation_date"],
            "manifest_row": record["row"],
            "alignment_confirmed": record["alignment_confirmed"],
            "dimensions": record["dimensions"],
            "image_path": record["image_path"].relative_to(manifest.parent).as_posix(),
            "mask_path": record["mask_path"].relative_to(manifest.parent).as_posix(),
        })

    report = {
        "status": "visual_gallery_generated",
        "manifest": manifest.name,
        "metadata": {
            "valid_pairs": len(valid),
            "rendered_pairs": len(entries),
            "excluded_rows": len(excluded),
            "unrendered_valid_pairs": max(0, len(valid) - len(entries)),
        },
        "rendered_pairs": entries,
        "excluded_rows": excluded,
        "limitations": [
            "The gallery is a human-review aid, not an automated registration or segmentation-quality assessment.",
            "Alignment confirmation is a curator attestation and is displayed as supplied.",
            "Class colors are arbitrary identifiers; consult upstream class definitions before assigning biological meaning.",
            "Visual overlays do not establish disease progression, validated severity, or treatment effectiveness.",
        ],
    }
    (output / "visual_inspection_index.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
