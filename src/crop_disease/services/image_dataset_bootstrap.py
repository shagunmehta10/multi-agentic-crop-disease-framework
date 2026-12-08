"""Provision a small, labelled and class-diverse PlantVillage smoke-test sample.

This deliberately avoids the Hugging Face Dataset Viewer API because that
service can be temporarily unavailable independently of the Hub file store.
Only versioned Parquet shards are read in small batches and only held-out
test rows matching the configured model classes are written to disk.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

DATASET_ID = "geraldmc/plantvillage-tiny"
DATASET_REVISION = "v0.1.0"
DEFAULT_SAMPLE_LIMIT = 25
MAX_IMAGE_BYTES = 8 * 1024 * 1024
BATCH_SIZE = 32


def bootstrap_plantvillage_test_sample(
    image_dir: str | Path,
    class_names: list[str],
    limit: int = DEFAULT_SAMPLE_LIMIT,
) -> dict[str, Any]:
    """Download a balanced sample, preferring one held-out image per class."""
    if not 1 <= limit <= 100:
        raise ValueError("sample limit must be between 1 and 100")
    root = Path(image_dir)
    root.mkdir(parents=True, exist_ok=True)
    allowed = set(class_names)
    if not allowed:
        raise ValueError("model class_names.json is empty")

    # Import the Parquet engine only when bootstrap is actually needed.
    import pyarrow.parquet as pq

    api = HfApi()
    files = api.list_repo_files(
        repo_id=DATASET_ID,
        repo_type="dataset",
        revision=DATASET_REVISION,
    )
    parquet_files = sorted(
        name for name in files
        if name.startswith("data/") and name.endswith(".parquet")
    )
    if not parquet_files:
        raise FileNotFoundError(
            f"No Parquet shards were found in {DATASET_ID}@{DATASET_REVISION}."
        )

    # Keep a small candidate pool from every matching class. Scan the full
    # tiny Parquet dataset before selecting so early Apple rows cannot hide
    # later crop families in a class-sorted shard.
    target_class_count = min(len(allowed), limit)
    max_per_class = max(1, math.ceil(limit / target_class_count))
    candidates: dict[str, list[bytes]] = {}
    skipped_labels = 0
    scanned_rows = 0
    candidate_count = 0

    for filename in parquet_files:
        shard_path = hf_hub_download(
            repo_id=DATASET_ID,
            filename=filename,
            repo_type="dataset",
            revision=DATASET_REVISION,
            cache_dir="/tmp/agromultiagent-dataset-cache",
        )
        parquet = pq.ParquetFile(shard_path)
        for batch in parquet.iter_batches(
            batch_size=BATCH_SIZE,
            columns=["image", "class_label", "split"],
        ):
            for row in batch.to_pylist():
                scanned_rows += 1
                label = row.get("class_label")
                if row.get("split") != "test":
                    continue
                if label not in allowed:
                    skipped_labels += 1
                    continue
                bucket = candidates.setdefault(label, [])
                if len(bucket) >= max_per_class:
                    continue
                image_info = row.get("image") or {}
                image_bytes = image_info.get("bytes") if isinstance(image_info, dict) else None
                if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
                    continue
                bucket.append(image_bytes)
                candidate_count += 1

    if not candidate_count:
        raise ValueError(
            "The Hub sample was reachable, but no held-out images matched the configured model classes."
        )

    # Round-robin crop families first, then disease classes within each
    # crop. This is more useful than class-only balancing when many labels
    # belong to Apple but other crops are also available.
    by_crop: dict[str, list[str]] = {}
    for label in candidates:
        crop = label.split("___", 1)[0].casefold() if "___" in label else "__unlabelled__"
        by_crop.setdefault(crop, []).append(label)
    for labels_for_crop in by_crop.values():
        labels_for_crop.sort()

    selected: list[tuple[str, bytes]] = []
    crops = sorted(by_crop)
    while len(selected) < limit:
        added_this_round = False
        for crop in crops:
            if len(selected) >= limit:
                break
            available = [label for label in by_crop[crop] if candidates[label]]
            if available:
                label = available[0]
                selected.append((label, candidates[label].pop(0)))
                added_this_round = True
        if not added_this_round:
            break

    downloaded: list[dict[str, str]] = []
    for index, (label, image_bytes) in enumerate(selected):
        target_dir = root / label
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"pv_test_{index:06d}.jpg"
        temporary = target.with_suffix(".download")
        try:
            temporary.write_bytes(image_bytes)
            with Image.open(temporary) as image:
                image.verify()
            temporary.replace(target)
        except Exception:
            temporary.unlink(missing_ok=True)
            continue
        downloaded.append({"path": str(target), "label": label})

    if not downloaded:
        raise ValueError("Matching test rows were found, but none contained a valid image.")

    manifest = {
        "dataset": DATASET_ID,
        "revision": DATASET_REVISION,
        "license": "CC0 1.0 as declared by the tiny dataset card; retain PlantVillage attribution.",
        "source_split": "test metadata field; only held-out rows are selected",
        "images_downloaded": len(downloaded),
        "rows_scanned": scanned_rows,
        "unmatched_test_labels": skipped_labels,
        "class_names_matched": sorted({item["label"] for item in downloaded}),
        "class_count": len({item["label"] for item in downloaded}),
        "crop_count": len({item["label"].split("___", 1)[0] for item in downloaded}),
        "crop_families": sorted({item["label"].split("___", 1)[0] for item in downloaded}),
        "selected_files": [item["path"] for item in downloaded],
        "image_directory": str(root),
        "sampling": "crop-round-robin-v2; one per crop family before additional classes within a crop",
        "use": "research_prototype_smoke_test_only_not_independent_accuracy_validation",
        "note": "Tiny is a debug-grade subset, not representative for model training or performance claims. Test membership is inherited from the full dataset's split.",
    }
    (root / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
