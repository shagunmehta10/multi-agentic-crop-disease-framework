"""Train and evaluate a reproducible MobileNetV2 PlantVillage baseline."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

from crop_disease.services.training import dataset_inventory_sha256, validate_split_directories
from crop_disease.services.experiment_tracking import create_experiment_manifest

IMAGE_SIZE = (224, 224)
DEFAULT_DATA = Path("data/processed/plantvillage")
DEFAULT_MODEL = Path("models/plant_disease_mobilenetv2.keras")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_split(directory: Path, batch_size: int, class_names: list[str], seed: int):
    return tf.keras.utils.image_dataset_from_directory(
        directory,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        label_mode="int",
        class_names=class_names,
        shuffle=directory.name == "train",
        seed=seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=3)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise SystemExit("--epochs, --batch-size, and --patience must be positive.")
    if not 0 < args.learning_rate < 1:
        raise SystemExit("--learning-rate must be between 0 and 1.")

    try:
        split_summary = validate_split_directories(args.data)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"PlantVillage split validation failed: {exc}") from exc

    class_names = split_summary["class_names"]
    if len(class_names) < 2:
        raise SystemExit("At least two classes are required for classification.")

    # Validate export metadata before allocating a model or starting expensive training.
    dataset_metadata_path = args.data / "dataset_metadata.json"
    dataset_metadata = None
    if dataset_metadata_path.is_file():
        try:
            dataset_metadata = json.loads(dataset_metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"Could not read dataset_metadata.json: {exc}") from exc
        if not isinstance(dataset_metadata, dict):
            raise SystemExit("dataset_metadata.json must contain a JSON object.")
        declared_classes = dataset_metadata.get("class_names")
        if declared_classes is not None and declared_classes != class_names:
            raise SystemExit(
                "dataset_metadata.json class_names do not match the sorted split directories; "
                "re-run the dataset export or correct its metadata before training."
            )
        declared_counts = dataset_metadata.get("counts")
        if isinstance(declared_counts, dict):
            for split, actual_count in split_summary["totals"].items():
                declared_count = declared_counts.get(split)
                if declared_count is not None and declared_count != actual_count:
                    raise SystemExit(
                        f"dataset_metadata.json count for {split} ({declared_count}) "
                        f"does not match actual image count ({actual_count})."
                    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    try:
        tf.config.experimental.enable_op_determinism()
        deterministic_ops = True
    except (AttributeError, RuntimeError):
        deterministic_ops = False

    train_ds = load_split(args.data / "train", args.batch_size, class_names, args.seed)
    validation_ds = load_split(args.data / "validation", args.batch_size, class_names, args.seed)
    test_ds = load_split(args.data / "test", args.batch_size, class_names, args.seed)

    preprocess = tf.keras.applications.mobilenet_v2.preprocess_input

    def prepare(images, labels):
        return preprocess(tf.cast(images, tf.float32)), labels

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(prepare, num_parallel_calls=autotune).prefetch(autotune)
    validation_ds = validation_ds.map(prepare, num_parallel_calls=autotune).prefetch(autotune)
    test_ds = test_ds.map(prepare, num_parallel_calls=autotune).prefetch(autotune)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="leaf_image")
    features = base(inputs, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D()(features)
    features = tf.keras.layers.Dropout(0.25)(features)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax", name="class_probabilities")(features)
    model = tf.keras.Model(inputs, outputs, name="plant_disease_mobilenetv2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    history_file = args.output.parent / "training_history.csv"
    plot_file = args.output.parent / "training_curves.png"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=args.patience, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=max(1, args.patience // 2),
            min_lr=1e-6,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(args.output), monitor="val_loss", save_best_only=True
        ),
        tf.keras.callbacks.CSVLogger(str(history_file)),
    ]

    started_at = datetime.now(timezone.utc)
    history = model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    # Save the learning curves as a standalone, reproducible visual artifact.
    epochs_completed = range(1, len(history.history.get("loss", [])) + 1)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs_completed, history.history.get("loss", []), label="Training")
    axes[0].plot(epochs_completed, history.history.get("val_loss", []), label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs_completed, history.history.get("accuracy", []), label="Training")
    axes[1].plot(epochs_completed, history.history.get("val_accuracy", []), label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(plot_file, dpi=160)
    plt.close(figure)

    best_model = tf.keras.models.load_model(args.output)
    test_loss, test_accuracy = best_model.evaluate(test_ds, verbose=1)
    y_true: list[int] = []
    y_pred: list[int] = []
    for images, labels in test_ds:
        probabilities = best_model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(probabilities.argmax(axis=1).tolist())

    report = classification_report(
        y_true, y_pred, labels=list(range(len(class_names))),
        target_names=class_names, output_dict=True, zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    class_file = args.output.parent / "class_names.json"
    class_file.write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    metrics = {
        "schema_version": "1.0",
        "model": "MobileNetV2 transfer learning; ImageNet backbone frozen",
        "dataset": "PlantVillage color",
        "created_at_utc": started_at.isoformat(),
        "training": {
            "seed": args.seed,
            "deterministic_ops_enabled": deterministic_ops,
            "requested_epochs": args.epochs,
            "completed_epochs": len(history.history.get("loss", [])),
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "early_stopping_patience": args.patience,
            "image_size": list(IMAGE_SIZE),
        },
        "environment": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "numpy": np.__version__,
            "scikit_learn": __import__("sklearn").__version__,
        },
        "dataset": {
            "inventory_sha256": dataset_inventory_sha256(args.data),
            "metadata_sha256": sha256_file(dataset_metadata_path) if dataset_metadata_path.is_file() else None,
            "metadata": dataset_metadata,
            "counts_by_split": split_summary["counts_by_split"],
            "totals": split_summary["totals"],
            "class_names": class_names,
        },
        "test": {
            "loss": float(test_loss),
            "accuracy": float(test_accuracy),
            "classification_report": report,
            "confusion_matrix": matrix.tolist(),
            "confusion_matrix_class_order": class_names,
            "sample_count": len(y_true),
        },
        "artifacts": {
            "model": args.output.name,
            "model_sha256": sha256_file(args.output),
            "class_names": class_file.name,
            "class_names_sha256": sha256_file(class_file),
            "training_history": history_file.name,
            "training_history_sha256": sha256_file(history_file),
            "training_curves": plot_file.name,
            "training_curves_sha256": sha256_file(plot_file),
        },
        "limitations": [
            "PlantVillage contains controlled images; test metrics do not establish field performance.",
            "The inventory SHA-256 fingerprints relative paths, file sizes, and full image-content hashes; it does not prove dataset authenticity.",
            "Reproducibility can vary across hardware, TensorFlow builds, and nondeterministic kernels despite fixed seeds.",
            "The external PlantDoc evaluation must be run separately using a reviewed class mapping.",
        ],
    }
    metrics_file = args.output.parent / "evaluation_metrics.json"
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved model: {args.output.resolve()}")
    print(f"Saved classes: {class_file.resolve()}")
    print(f"Saved training history: {history_file.resolve()}")
    print(f"Saved training curves: {plot_file.resolve()}")
    print(f"Saved metrics: {metrics_file.resolve()}")
    manifest = create_experiment_manifest(
        task="plantvillage_mobilenetv2_training",
        inputs={
            "dataset_inventory_sha256": metrics["dataset"]["inventory_sha256"],
            "dataset_metadata_sha256": metrics["dataset"]["metadata_sha256"],
            "class_names": class_names,
        },
        parameters=metrics["training"],
        environment=metrics["environment"],
        artifacts={
            "model": args.output,
            "class_names": class_file,
            "training_history": history_file,
            "training_curves": plot_file,
            "evaluation_metrics": metrics_file,
        },
        output_dir=args.output.parent / "experiments",
    )
    metrics["experiment"] = {
        "run_id": manifest["run_id"],
        "manifest_path": f"experiments/{manifest['manifest_path']}",
    }
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Experiment run: {manifest['run_id']}")
    print(f"Saved experiment manifest: {(args.output.parent / 'experiments' / manifest['manifest_path']).resolve()}")
    print(f"PlantVillage test accuracy: {test_accuracy:.4f} (controlled dataset only)")


if __name__ == "__main__":
    main()
