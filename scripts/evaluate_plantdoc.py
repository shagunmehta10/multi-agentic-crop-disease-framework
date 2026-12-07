"""Evaluate MobileNetV2 on PlantDoc's standardized COCO test split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from crop_disease.services.experiment_tracking import create_experiment_manifest
from crop_disease.services.plantdoc_evaluation import (
    build_reproducibility_metadata,
    evaluate_plantdoc_records,
    load_coco_records,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plantdoc-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/plant_disease_mobilenetv2.keras"))
    parser.add_argument("--class-names", type=Path, default=Path("models/class_names.json"))
    parser.add_argument("--mapping", type=Path, required=True,
                        help="Reviewed JSON object mapping exact PlantDoc label names to model class names.")
    parser.add_argument("--output", type=Path, default=Path("reports/plantdoc_evaluation.json"))
    args = parser.parse_args()

    for path in (args.model, args.class_names, args.mapping):
        if not path.is_file():
            raise SystemExit(f"Missing required file: {path}")
    class_names = json.loads(args.class_names.read_text(encoding="utf-8"))
    mapping = json.loads(args.mapping.read_text(encoding="utf-8"))
    if not isinstance(class_names, list) or not all(isinstance(name, str) for name in class_names):
        raise SystemExit("Model class-names JSON must be an array of class-name strings.")
    if not isinstance(mapping, dict):
        raise SystemExit("Mapping JSON must be an object: PlantDoc label -> model class.")

    records, id_to_name, source_paths = load_coco_records(args.plantdoc_root)

    # Keep TensorFlow optional for core CI and fail with an actionable message locally.
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise SystemExit(
            "TensorFlow is required only to load the trained model. Install the project's "
            "documented model-training dependencies in your Python 3.12 environment."
        ) from exc
    model = tf.keras.models.load_model(args.model)
    result = evaluate_plantdoc_records(
        root=args.plantdoc_root,
        records=records,
        id_to_name=id_to_name,
        mapping=mapping,
        class_names=class_names,
        model=model,
    )
    result["reproducibility"] = build_reproducibility_metadata(
        model_path=args.model,
        class_names_path=args.class_names,
        mapping_path=args.mapping,
        source_paths=source_paths,
    )
    result["reproducibility"]["dataset_root_name"] = args.plantdoc_root.name
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    manifest = create_experiment_manifest(
        task="plantdoc_external_evaluation",
        inputs={
            "model_sha256": result["reproducibility"]["sha256"]["model"],
            "class_names_sha256": result["reproducibility"]["sha256"]["class_names"],
            "mapping_sha256": result["reproducibility"]["sha256"]["mapping"],
            "source_sha256": {
                name: result["reproducibility"]["sha256"][name]
                for name in ("annotations", "labelmap")
            },
        },
        parameters={"input_size": [224, 224], "reviewed_mapping": mapping},
        environment={"numpy": __import__("numpy").__version__},
        artifacts={"evaluation_report": args.output},
        output_dir=args.output.parent / "experiments",
    )
    result["experiment"] = {
        "run_id": manifest["run_id"],
        "manifest_path": f"experiments/{manifest['manifest_path']}",
    }
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Evaluated mapped images: {result['evaluated_images']}")
    print(f"Skipped images: {sum(result['skipped_images'].values())} ({result['skipped_images']})")
    print(f"Accuracy on mapped subset: {result['metrics']['accuracy']:.4f}")
    print(f"Macro-F1 on supported mapped classes: {result['metrics']['macro_f1_supported_classes']:.4f}")
    print(f"Saved report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
