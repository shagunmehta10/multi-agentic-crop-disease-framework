"""Fetch a tiny, labelled PlantVillage research sample on demand.

Only rows marked split='test' in the CC0 re-packaging are downloaded. The
source images and labels remain isolated in the image lane; no QA cards or
agricultural treatment evidence are mixed into this directory.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

DATASET_ID = "geraldmc/plantvillage-full"
DATASET_REVISION = "v0.1.0"
ROWS_API = "https://datasets-server.huggingface.co/filter"
DEFAULT_SAMPLE_LIMIT = 25
MAX_IMAGE_BYTES = 8 * 1024 * 1024


def bootstrap_plantvillage_test_sample(
    image_dir: str | Path,
    class_names: list[str],
    limit: int = DEFAULT_SAMPLE_LIMIT,
) -> dict[str, Any]:
    """Download up to limit test-split images whose labels exist in model classes."""
    if not 1 <= limit <= 100:
        raise ValueError("sample limit must be between 1 and 100")
    root = Path(image_dir)
    root.mkdir(parents=True, exist_ok=True)
    allowed = set(class_names)
    if not allowed:
        raise ValueError("model class_names.json is empty")

    params = {
        "dataset": DATASET_ID,
        "config": "default",
        "split": "train",
        # Dataset Viewer SQL predicates require double-quoted column names.
        "where": '"split"=\'test\'',
        "offset": 0,
        "length": 100,
    }
    downloaded: list[dict[str, str]] = []
    skipped_labels = 0
    with httpx.Client(timeout=httpx.Timeout(45.0, connect=15.0), follow_redirects=True) as client:
        response = client.get(ROWS_API, params=params)
        response.raise_for_status()
        payload = response.json()
        rows = payload.get("rows", [])
        for item in rows:
            row = item.get("row", {})
            label = row.get("class_label")
            image_info = row.get("image") or row.get("img")
            if label not in allowed:
                skipped_labels += 1
                continue
            if not isinstance(image_info, dict) or not image_info.get("src"):
                continue
            target_dir = root / label
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / f"pv_test_{int(item.get('row_idx', len(downloaded))):06d}.jpg"
            if target.exists() and target.stat().st_size > 0:
                downloaded.append({"path": str(target), "label": label})
                if len(downloaded) >= limit:
                    break
                continue
            image_response = client.get(image_info["src"])
            image_response.raise_for_status()
            content = image_response.content
            if not content or len(content) > MAX_IMAGE_BYTES:
                continue
            with Image.open(io.BytesIO(content)) as image:
                image.verify()
            temporary = target.with_suffix(".download")
            temporary.write_bytes(content)
            temporary.replace(target)
            downloaded.append({"path": str(target), "label": label})
            if len(downloaded) >= limit:
                break

    manifest = {
        "dataset": DATASET_ID,
        "revision": DATASET_REVISION,
        "license": "Upstream PlantVillage is CC BY-SA 3.0; the mirror lists CC0-1.0. Preserve upstream attribution and review rights before redistribution.",
        "source_split": "test metadata field in the publisher's leaf-grouped re-packaging",
        "images_downloaded": len(downloaded),
        "class_names_matched": sorted({item["label"] for item in downloaded}),
        "image_directory": str(root),
        "use": "research_prototype_inference_smoke_test_only_not_independent_accuracy_validation",
        "note": "This re-packaging's split is not asserted to be identical to the original Mohanty split or independent of the deployed model's training data.",
    }
    (root / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
