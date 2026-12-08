"""Provision a small, labelled PlantVillage smoke-test sample from the Hub.

This deliberately avoids the Hugging Face Dataset Viewer API because that
service can be temporarily unavailable independently of the Hub file store.
Only the versioned tiny research subset is downloaded; Parquet is read in small
batches and only matching held-out rows are written to the image directory.
"""
from __future__ import annotations

import json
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
    """Download up to limit held-out images matching the configured model classes."""
    if not 1 <= limit <= 100:
        raise ValueError("sample limit must be between 1 and 100")
    root = Path(image_dir)
    root.mkdir(parents=True, exist_ok=True)
    allowed = set(class_names)
    if not allowed:
        raise ValueError("model class_names.json is empty")

    # Import the Parquet engine only when bootstrap is actually needed. This
    # keeps normal API startup and local-dataset runs lighter on the free tier.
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

    downloaded: list[dict[str, str]] = []
    skipped_labels = 0
    scanned_rows = 0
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
                image_info = row.get("image") or {}
                image_bytes = image_info.get("bytes") if isinstance(image_info, dict) else None
                if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
                    continue

                target_dir = root / label
                target_dir.mkdir(parents=True, exist_ok=True)
                target = target_dir / f"pv_test_{len(downloaded):06d}.jpg"
                if target.exists() and target.stat().st_size > 0:
                    downloaded.append({"path": str(target), "label": label})
                    if len(downloaded) >= limit:
                        break
                    continue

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
                if len(downloaded) >= limit:
                    break
            if len(downloaded) >= limit:
                break
        if len(downloaded) >= limit:
            break

    if not downloaded:
        raise ValueError(
            "The Hub sample was reachable, but no held-out images matched the configured model classes."
        )

    manifest = {
        "dataset": DATASET_ID,
        "revision": DATASET_REVISION,
        "license": "CC0 1.0 as declared by the tiny dataset card; retain PlantVillage attribution.",
        "source_split": "test metadata field; only held-out rows are selected",
        "images_downloaded": len(downloaded),
        "rows_scanned": scanned_rows,
        "unmatched_test_labels": skipped_labels,
        "class_names_matched": sorted({item["label"] for item in downloaded}),
        "image_directory": str(root),
        "use": "research_prototype_smoke_test_only_not_independent_accuracy_validation",
        "note": "Tiny is a debug-grade subset, not representative for model training or performance claims. The test membership is inherited from the full dataset's split.",
    }
    (root / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
