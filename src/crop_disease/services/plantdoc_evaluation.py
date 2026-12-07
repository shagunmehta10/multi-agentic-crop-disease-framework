"""Dependency-light PlantDoc external-domain evaluation utilities.

This module intentionally avoids importing TensorFlow or scikit-learn so its
data validation and metric calculations can run in the core CI environment.
"""
from __future__ import annotations

import hashlib
import json
import platform
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

IMAGE_SIZE = (224, 224)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_file(root: Path, value: str) -> Path | None:
    if not value:
        return None
    relative = Path(value)
    if relative.is_absolute():
        return None
    try:
        candidate = (root / relative).resolve(strict=True)
        if candidate.is_relative_to(root.resolve()) and candidate.is_file():
            return candidate
    except (OSError, RuntimeError):
        return None
    return None


def load_coco_records(root: str | Path) -> tuple[list[dict], dict[int, str], dict[str, str]]:
    """Load image records and category names from the standardized PlantDoc layout."""
    root = Path(root).resolve(strict=True)
    annotation_path = root / "annotations" / "plant_diseases_instances_test.json"
    labelmap_path = root / "plant_diseases" / "labelmap.json"
    if not annotation_path.is_file() or not labelmap_path.is_file():
        raise FileNotFoundError(
            "Expected annotations/plant_diseases_instances_test.json and "
            "plant_diseases/labelmap.json under PlantDoc root"
        )
    coco = json.loads(annotation_path.read_text(encoding="utf-8"))
    labelmap = json.loads(labelmap_path.read_text(encoding="utf-8"))
    if not isinstance(coco.get("images"), list) or not isinstance(coco.get("annotations"), list):
        raise ValueError("PlantDoc COCO JSON must contain images and annotations arrays")
    if not isinstance(labelmap, list):
        raise ValueError("PlantDoc labelmap must be a JSON array")

    id_to_name: dict[int, str] = {}
    for item in labelmap:
        if not isinstance(item, dict) or not item.get("object_name"):
            continue
        name = str(item["object_name"]).strip()
        if not name or name.lower() == "background":
            continue
        category_id = int(item.get("label_id", item.get("id")))
        if category_id in id_to_name and id_to_name[category_id] != name:
            raise ValueError(f"Conflicting PlantDoc category id: {category_id}")
        id_to_name[category_id] = name

    image_ids = set()
    categories_by_image: dict[int, set[int]] = {}
    for image in coco["images"]:
        if not isinstance(image, dict) or "id" not in image:
            raise ValueError("Every COCO image entry must have an id")
        image_id = int(image["id"])
        if image_id in image_ids:
            raise ValueError(f"Duplicate COCO image id: {image_id}")
        image_ids.add(image_id)
    for annotation in coco["annotations"]:
        if not isinstance(annotation, dict) or "image_id" not in annotation:
            continue
        image_id = int(annotation["image_id"])
        if image_id not in image_ids:
            continue
        category_id = annotation.get("category_id")
        if category_id is not None:
            categories_by_image.setdefault(image_id, set()).add(int(category_id))

    records = [
        {
            "image": image,
            "category_ids": categories_by_image.get(int(image["id"]), set()),
        }
        for image in coco["images"]
    ]
    return records, id_to_name, {
        "annotations": str(annotation_path),
        "labelmap": str(labelmap_path),
    }


def _resolve_image(root: Path, file_name: str) -> Path | None:
    relative = Path(file_name)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    direct = _safe_file(root, file_name)
    if direct:
        return direct
    # The standardized archive sometimes stores COCO filenames relative to
    # its image directory. Only the basename fallback is allowed.
    basename = Path(file_name).name
    if basename in {"", ".", ".."}:
        return None
    return _safe_file(root, str(Path("plant_diseases") / "images" / basename))


def classification_metrics(y_true: list[int], y_pred: list[int], class_names: list[str]) -> dict:
    """Compute confusion matrix and per-class/macro/weighted metrics."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("metrics_require_equal_non_empty_label_arrays")
    count = len(class_names)
    if any(value < 0 or value >= count for value in y_true + y_pred):
        raise ValueError("class_index_out_of_range")

    matrix = np.zeros((count, count), dtype=np.int64)
    for actual, predicted in zip(y_true, y_pred):
        matrix[actual, predicted] += 1

    per_class = {}
    supported = []
    weighted_precision = weighted_recall = weighted_f1 = 0.0
    for index, name in enumerate(class_names):
        tp = int(matrix[index, index])
        support = int(matrix[index, :].sum())
        predicted_count = int(matrix[:, index].sum())
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1_score": round(f1, 6),
            "support": support,
        }
        if support:
            supported.append((precision, recall, f1, support))
            weighted_precision += precision * support
            weighted_recall += recall * support
            weighted_f1 += f1 * support

    supported_count = len(supported)
    total = len(y_true)
    return {
        "accuracy": round(float(np.trace(matrix) / total), 6),
        "macro_precision_supported_classes": round(sum(x[0] for x in supported) / supported_count, 6),
        "macro_recall_supported_classes": round(sum(x[1] for x in supported) / supported_count, 6),
        "macro_f1_supported_classes": round(sum(x[2] for x in supported) / supported_count, 6),
        "weighted_precision": round(weighted_precision / total, 6),
        "weighted_recall": round(weighted_recall / total, 6),
        "weighted_f1": round(weighted_f1 / total, 6),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_class_order": class_names,
        "macro_average_note": "Macro metrics average only classes with at least one ground-truth example in this mapped evaluation subset.",
    }


def evaluate_plantdoc_records(
    *,
    root: str | Path,
    records: list[dict],
    id_to_name: dict[int, str],
    mapping: dict[str, str],
    class_names: list[str],
    model: Any,
    input_size: tuple[int, int] = IMAGE_SIZE,
) -> dict:
    """Evaluate a Keras-like model on eligible mapped single-label PlantDoc images."""
    root = Path(root).resolve(strict=True)
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("mapping_must_be_non_empty_object")
    if len(set(class_names)) != len(class_names) or not class_names:
        raise ValueError("model_class_names_must_be_non_empty_and_unique")
    unknown_targets = sorted(set(mapping.values()) - set(class_names))
    if unknown_targets:
        raise ValueError(f"mapping_targets_absent_from_model_class_list:{unknown_targets}")
    unknown_sources = sorted(set(mapping) - set(id_to_name.values()))
    if unknown_sources:
        raise ValueError(f"mapping_sources_absent_from_plantdoc_labelmap:{unknown_sources}")

    y_true: list[int] = []
    y_pred: list[int] = []
    skipped: Counter[str] = Counter()
    mapped_label_counts: Counter[str] = Counter()

    for record in records:
        category_ids = record["category_ids"]
        if len(category_ids) != 1:
            skipped["zero_or_multiple_labels"] += 1
            continue
        category_id = next(iter(category_ids))
        source_label = id_to_name.get(category_id)
        target_class = mapping.get(source_label) if source_label else None
        if not source_label or not target_class:
            skipped["unmapped_label"] += 1
            continue
        image_meta = record["image"]
        image_path = _resolve_image(root, str(image_meta.get("file_name", "")))
        if image_path is None:
            skipped["missing_or_unsafe_image_path"] += 1
            continue
        try:
            with Image.open(image_path) as source:
                source.load()
                image = source.convert("RGB").resize(input_size)
                batch = np.asarray(image, dtype=np.float32)[None, ...]
        except (UnidentifiedImageError, OSError, ValueError):
            skipped["unreadable_image"] += 1
            continue

        # Equivalent to tf.keras.applications.mobilenet_v2.preprocess_input.
        batch = batch / 127.5 - 1.0
        try:
            output = np.asarray(model.predict(batch, verbose=0), dtype=np.float64)
        except (ValueError, TypeError, RuntimeError):
            skipped["model_prediction_error"] += 1
            continue
        if output.shape != (1, len(class_names)) or not np.isfinite(output).all():
            skipped["invalid_model_output"] += 1
            continue
        y_true.append(class_names.index(target_class))
        y_pred.append(int(np.argmax(output[0])))
        mapped_label_counts[source_label] += 1

    if not y_true:
        raise ValueError("no_evaluable_plantdoc_images_check_mapping_and_dataset_paths")
    metrics = classification_metrics(y_true, y_pred, class_names)
    return {
        "dataset": "PlantDoc standardized COCO test split",
        "evaluated_images": len(y_true),
        "skipped_images": dict(sorted(skipped.items())),
        "mapped_source_label_counts": dict(sorted(mapped_label_counts.items())),
        "mapping": mapping,
        "metrics": metrics,
        "limitations": [
            "Only images with exactly one annotated category and an explicit reviewed label mapping are evaluated.",
            "PlantDoc taxonomy differs from PlantVillage; unmapped labels and multi-label images are excluded and counted.",
            "Metrics describe only the mapped subset of this external test split and are not directly comparable with PlantVillage test accuracy.",
            "PlantDoc images may have varied capture conditions, sources, and annotation quality; this evaluation does not establish performance across all farms, regions, devices, or crops.",
            "This classifier evaluation does not evaluate segmentation masks or disease progression.",
            "Check PlantDoc source terms and image-level copyright before redistributing images or derived datasets.",
        ],
    }


def build_reproducibility_metadata(
    *,
    model_path: Path,
    class_names_path: Path,
    mapping_path: Path,
    source_paths: dict[str, str],
) -> dict:
    inputs = {
        "model": model_path,
        "class_names": class_names_path,
        "mapping": mapping_path,
        **{name: Path(path) for name, path in source_paths.items()},
    }
    return {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "sha256": {
            name: sha256_file(path)
            for name, path in inputs.items()
        },
        "model_file": model_path.name,
        "class_names_file": class_names_path.name,
        "mapping_file": mapping_path.name,
    }
