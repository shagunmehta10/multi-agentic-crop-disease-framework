"""Evaluate a trained PlantVillage classifier on PlantDoc's held-out COCO test split.

A reviewed label mapping is required because PlantDoc and PlantVillage taxonomies
are not identical. Images with zero or multiple distinct labels are skipped.
This is an external-domain diagnostic, not a claim of universal field accuracy.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

IMAGE_SIZE = (224, 224)


def load_coco_records(root: Path) -> tuple[list[dict], dict[int, str]]:
    annotation_path = root / "annotations" / "plant_diseases_instances_test.json"
    labelmap_path = root / "plant_diseases" / "labelmap.json"
    if not annotation_path.is_file() or not labelmap_path.is_file():
        raise SystemExit(
            "Expected standardized PlantDoc files: annotations/plant_diseases_instances_test.json "
            "and plant_diseases/labelmap.json"
        )

    coco = json.loads(annotation_path.read_text(encoding="utf-8"))
    labelmap = json.loads(labelmap_path.read_text(encoding="utf-8"))
    id_to_name = {
        int(item.get("label_id", item.get("id"))): str(item["object_name"])
        for item in labelmap
        if item.get("object_name") and item.get("object_name") != "background"
    }
    annotations = defaultdict(set)
    for item in coco.get("annotations", []):
        category_id = item.get("category_id")
        if category_id is not None:
            annotations[item["image_id"]].add(int(category_id))
    records = []
    for image in coco.get("images", []):
        records.append({
            "image": image,
            "category_ids": annotations.get(image["id"], set()),
            "image_root": root,
        })
    return records, id_to_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plantdoc-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/plant_disease_mobilenetv2.keras"))
    parser.add_argument("--class-names", type=Path, default=Path("models/class_names.json"))
    parser.add_argument("--mapping", type=Path, required=True,
                        help="JSON object mapping exact PlantDoc label names to PlantVillage class names.")
    parser.add_argument("--output", type=Path, default=Path("models/plantdoc_evaluation.json"))
    args = parser.parse_args()

    for path in (args.model, args.class_names, args.mapping):
        if not path.is_file():
            raise SystemExit(f"Missing required file: {path}")

    class_names = json.loads(args.class_names.read_text(encoding="utf-8"))
    mapping = json.loads(args.mapping.read_text(encoding="utf-8"))
    if not isinstance(mapping, dict):
        raise SystemExit("Mapping JSON must be an object: PlantDoc label -> PlantVillage class.")
    unknown_targets = sorted(set(mapping.values()) - set(class_names))
    if unknown_targets:
        raise SystemExit(f"Mapping targets absent from model class list: {unknown_targets}")

    records, id_to_name = load_coco_records(args.plantdoc_root)
    model = tf.keras.models.load_model(args.model)
    y_true, y_pred, skipped = [], [], defaultdict(int)

    for record in records:
        category_ids = record["category_ids"]
        if len(category_ids) != 1:
            skipped["zero_or_multiple_labels"] += 1
            continue
        category_id = next(iter(category_ids))
        source_label = id_to_name.get(category_id)
        target_class = mapping.get(source_label)
        if not source_label or not target_class:
            skipped["unmapped_label"] += 1
            continue

        relative_path = Path(record["image"].get("file_name", ""))
        candidates = [
            args.plantdoc_root / relative_path,
            args.plantdoc_root / "plant_diseases" / "images" / relative_path.name,
        ]
        image_path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if image_path is None:
            skipped["missing_image"] += 1
            continue

        try:
            with Image.open(image_path) as source:
                image = source.convert("RGB").resize(IMAGE_SIZE)
                batch = np.asarray(image, dtype=np.float32)[None, ...]
        except (OSError, ValueError):
            skipped["unreadable_image"] += 1
            continue

        batch = tf.keras.applications.mobilenet_v2.preprocess_input(batch)
        probabilities = model.predict(batch, verbose=0)[0]
        if len(probabilities) != len(class_names) or not np.isfinite(probabilities).all():
            skipped["invalid_model_output"] += 1
            continue
        y_true.append(class_names.index(target_class))
        y_pred.append(int(np.argmax(probabilities)))

    if not y_true:
        raise SystemExit("No evaluable PlantDoc images. Check the mapping and dataset paths.")

    labels = list(range(len(class_names)))
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names,
        output_dict=True, zero_division=0,
    )
    result = {
        "model": str(args.model),
        "dataset": "PlantDoc standardized COCO test split",
        "evaluated_images": len(y_true),
        "skipped_images": dict(skipped),
        "mapping": mapping,
        "accuracy_on_mapped_subset": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "limitations": [
            "Only images with exactly one annotated category and an explicit reviewed label mapping are evaluated.",
            "PlantDoc taxonomy differs from PlantVillage; unmapped labels are excluded and reported.",
            "This subset score is not directly comparable with PlantVillage test accuracy.",
            "Web-sourced images may have uncertain original image copyright; check source terms before redistribution.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Evaluated mapped images: {len(y_true)}")
    print(f"Skipped images: {sum(skipped.values())} ({dict(skipped)})")
    print(f"Accuracy on mapped subset: {result['accuracy_on_mapped_subset']:.4f}")
    print(f"Saved report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
