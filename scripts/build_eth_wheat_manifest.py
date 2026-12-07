"""Create a normalized manifest from the ETH wheat raw-image layout.

Sequence grouping follows the upstream SYMPATHIQUE-Wheat DatasetTools.utils.get_series
rule: underscore-separated filename tokens 3 and 4 (zero-based indices 2 and 3).
The caller must explicitly point to a directory containing aligned symptom masks.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg"}
SEQUENCE_PATTERN = re.compile(r"^ESWW\d+_\d+$")
FIELDS = ["sequence_id", "observation_date", "image_path", "mask_path", "alignment_confirmed"]


def sequence_id_from_filename(path: Path) -> str:
    tokens = path.stem.split("_")
    if len(tokens) < 4:
        raise ValueError("filename_has_fewer_than_four_underscore_tokens")
    sequence_id = "_".join(tokens[2:4])
    if not SEQUENCE_PATTERN.fullmatch(sequence_id):
        raise ValueError("filename_does_not_contain_expected_leaf_sequence_id")
    return sequence_id


def observation_date_from_path(path: Path) -> str:
    # ETH dataset stores raw observations under raw/YYYY/YYYYMMDD/.
    folder = path.parent.name
    try:
        parsed = date.fromisoformat(f"{folder[:4]}-{folder[4:6]}-{folder[6:8]}")
    except (ValueError, IndexError) as exc:
        raise ValueError("image_not_inside_YYYY_YYYYMMDD_date_folder") from exc
    if parsed.strftime("%Y%m%d") != folder:
        raise ValueError("image_not_inside_YYYY_YYYYMMDD_date_folder")
    if path.parent.parent.name != folder[:4]:
        raise ValueError("year_directory_does_not_match_observation_date")
    return parsed.isoformat()


def build_manifest(raw_root: Path, aligned_mask_root: Path, manifest_path: Path, alignment_confirmed: bool) -> dict:
    raw_root = raw_root.resolve()
    aligned_mask_root = aligned_mask_root.resolve()
    manifest_path = manifest_path.resolve()
    if not raw_root.is_dir() or not aligned_mask_root.is_dir():
        raise NotADirectoryError("Raw-image root and aligned-mask root must both exist.")
    mask_index: dict[str, list[Path]] = {}
    for mask in aligned_mask_root.rglob("*"):
        if mask.is_file() and mask.suffix.lower() == ".png":
            mask_index.setdefault(mask.stem, []).append(mask.resolve())

    rows = []
    exclusions = []
    for image in sorted(p for p in raw_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES):
        try:
            sequence_id = sequence_id_from_filename(image)
            observed = observation_date_from_path(image)
        except ValueError as exc:
            exclusions.append({"image": str(image), "reason": str(exc)})
            continue
        matches = mask_index.get(image.stem, [])
        if not matches:
            exclusions.append({"image": str(image), "reason": "aligned_mask_not_found_for_exact_image_stem"})
            continue
        if len(matches) > 1:
            exclusions.append({"image": str(image), "reason": "multiple_aligned_masks_match_image_stem"})
            continue
        image_rel = Path(__import__("os").path.relpath(image, manifest_path.parent))
        mask_rel = Path(__import__("os").path.relpath(matches[0], manifest_path.parent))
        rows.append({
            "sequence_id": sequence_id,
            "observation_date": observed,
            "image_path": image_rel.as_posix(),
            "mask_path": mask_rel.as_posix(),
            "alignment_confirmed": "true" if alignment_confirmed else "false",
        })

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(row["sequence_id"] for row in rows)
    report = {
        "raw_root": str(raw_root),
        "aligned_mask_root": str(aligned_mask_root),
        "alignment_confirmation_supplied": alignment_confirmed,
        "candidate_manifest": str(manifest_path),
        "matched_observations": len(rows),
        "unique_sequences": len(counts),
        "sequences_with_at_least_two_observations": sum(n >= 2 for n in counts.values()),
        "excluded_images": len(exclusions),
        "exclusions": exclusions,
        "limitations": [
            "Sequence IDs are parsed using the upstream SYMPATHIQUE-Wheat filename grouping rule and must be checked against the dataset metadata.",
            "Exact-stem mask matching is a conservative candidate join; verify mask provenance and processing version.",
            "The alignment confirmation flag is an explicit operator attestation, not an automated registration-quality test.",
            "The generated manifest is a candidate inventory, not a completed scientific evaluation.",
        ],
    }
    report_path = manifest_path.with_suffix(".inventory.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True, help="ETH dataset raw root containing YYYY/YYYYMMDD/*.JPG")
    parser.add_argument("--aligned-mask-root", type=Path, required=True, help="Directory containing processed aligned symptom masks")
    parser.add_argument("--manifest", type=Path, default=Path("data/wheat/manifest.csv"))
    parser.add_argument("--confirm-aligned-mask-provenance", action="store_true",
                        help="Attest that the selected mask directory contains geometrically aligned masks for these same leaf images.")
    args = parser.parse_args()
    report = build_manifest(args.raw_root, args.aligned_mask_root, args.manifest, args.confirm_aligned_mask_provenance)
    print(f"Matched observations: {report['matched_observations']}")
    print(f"Unique sequences: {report['unique_sequences']}")
    print(f"Sequences with >=2 observations: {report['sequences_with_at_least_two_observations']}")
    print(f"Excluded images: {report['excluded_images']}")
    print(f"Candidate manifest: {report['candidate_manifest']}")
    print(f"Inventory report: {Path(report['candidate_manifest']).with_suffix('.inventory.json')}")


if __name__ == "__main__":
    main()
