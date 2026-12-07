"""Train a MobileNetV2 transfer-learning baseline on exported PlantVillage folders."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import tensorflow as tf
from sklearn.metrics import classification_report

IMAGE_SIZE = (224, 224)
DEFAULT_DATA = Path("data/processed/plantvillage")
DEFAULT_MODEL = Path("models/plant_disease_mobilenetv2.keras")


def load_split(directory: Path, batch_size: int, class_names: list[str] | None = None):
    return tf.keras.utils.image_dataset_from_directory(
        directory,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        label_mode="int",
        class_names=class_names,
        shuffle=directory.name == "train",
        seed=42,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    train_dir = args.data / "train"
    validation_dir = args.data / "validation"
    test_dir = args.data / "test"
    for folder in (train_dir, validation_dir, test_dir):
        if not folder.is_dir():
            raise SystemExit(f"Missing {folder}. Run scripts/download_plantvillage.py first.")

    train_ds = load_split(train_dir, args.batch_size)
    class_names = train_ds.class_names
    validation_ds = load_split(validation_dir, args.batch_size, class_names)
    test_ds = load_split(test_dir, args.batch_size, class_names)

    preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(lambda x, y: (preprocess(tf.cast(x, tf.float32)), y)).prefetch(autotune)
    validation_ds = validation_ds.map(lambda x, y: (preprocess(tf.cast(x, tf.float32)), y)).prefetch(autotune)
    test_ds = test_ds.map(lambda x, y: (preprocess(tf.cast(x, tf.float32)), y)).prefetch(autotune)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="plant_disease_mobilenetv2")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(str(args.output), monitor="val_loss", save_best_only=True),
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model.fit(train_ds, validation_data=validation_ds, epochs=args.epochs, callbacks=callbacks)

    best_model = tf.keras.models.load_model(args.output)
    loss, accuracy = best_model.evaluate(test_ds, verbose=1)
    y_true = []
    y_pred = []
    for images, labels in test_ds:
        probabilities = best_model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(probabilities.argmax(axis=1).tolist())
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)

    class_file = args.output.parent / "class_names.json"
    class_file.write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    metrics = {
        "model": "MobileNetV2 transfer learning",
        "dataset": "PlantVillage color",
        "test_loss": float(loss),
        "test_accuracy": float(accuracy),
        "classification_report": report,
        "limitations": [
            "PlantVillage is a controlled-image dataset; results do not establish field performance.",
            "Evaluate separately on PlantDoc or other natural-background field images.",
        ],
    }
    metrics_file = args.output.parent / "evaluation_metrics.json"
    metrics_file.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved model: {args.output.resolve()}")
    print(f"Saved classes: {class_file.resolve()}")
    print(f"Test accuracy: {accuracy:.4f} (PlantVillage test split only)")


if __name__ == "__main__":
    main()
