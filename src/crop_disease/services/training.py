"""Dependency-light dataset checks and provenance helpers for vision training."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def validate_split_directories(data_root: str | Path) -> dict[str, Any]:
    """Validate train/validation/test class folders and return stable counts."""
    root = Path(data_root).resolve(strict=True)
    splits: dict[str, dict[str, int]] = {}
    expected_classes: set[str] | None = None
    for split in ("train", "validation", "test"):
        directory = root / split
        if not directory.is_dir():
            raise FileNotFoundError(f"missing_split_directory:{split}")
        class_dirs = sorted(p for p in directory.iterdir() if p.is_dir())
        classes = {p.name for p in class_dirs}
        if not classes:
            raise ValueError(f"no_class_directories:{split}")
        if expected_classes is None:
            expected_classes = classes
        elif classes != expected_classes:
            missing = sorted(expected_classes - classes)
            unexpected = sorted(classes - expected_classes)
            raise ValueError(
                f"class_directory_mismatch:{split}:missing={missing}:unexpected={unexpected}"
            )
        split_counts: dict[str, int] = {}
        for class_dir in class_dirs:
            count = sum(
                1 for path in class_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
            if count == 0:
                raise ValueError(f"empty_class_directory:{split}/{class_dir.name}")
            split_counts[class_dir.name] = count
        splits[split] = split_counts

    return {
        "class_names": sorted(expected_classes or set()),
        "counts_by_split": splits,
        "totals": {
            split: sum(class_counts.values())
            for split, class_counts in splits.items()
        },
    }


def dataset_inventory_sha256(data_root: str | Path) -> str:
    """Hash every image byte plus its relative path for an exact dataset fingerprint."""
    root = Path(data_root).resolve(strict=True)
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            entries.append({
                "path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": digest.hexdigest(),
            })
    if not entries:
        raise ValueError("dataset_contains_no_supported_images")
    payload = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
