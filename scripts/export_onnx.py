"""Export the trained Keras MobileNetV2 classifier to ONNX and verify parity."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import tf2onnx
import onnxruntime as ort


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/plant_disease_mobilenetv2.keras"))
    parser.add_argument("--classes", type=Path, default=Path("models/class_names.json"))
    parser.add_argument("--output", type=Path, default=Path("models/plant_disease_mobilenetv2.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    if not args.model.is_file() or not args.classes.is_file():
        raise SystemExit("Both the trained .keras model and matching class_names.json are required.")

    classes = json.loads(args.classes.read_text(encoding="utf-8"))
    if not isinstance(classes, list) or not classes or not all(isinstance(x, str) and x.strip() for x in classes):
        raise SystemExit("Class-name file must contain a non-empty list of strings.")

    model = tf.keras.models.load_model(args.model, compile=False)
    if len(model.output_shape) != 2 or model.output_shape[-1] != len(classes):
        raise SystemExit("Keras output class count does not match class_names.json.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    signature = (tf.TensorSpec((None, 224, 224, 3), tf.float32, name="leaf_image"),)
    tf2onnx.convert.from_keras(
        model,
        input_signature=signature,
        opset=args.opset,
        output_path=str(args.output),
    )

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session_options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(args.output),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # Training applies MobileNetV2 preprocess_input before calling the model.
    # Match that same [-1, 1] tensor during ONNX parity validation.
    sample_rgb = np.random.default_rng(42).uniform(
        0.0, 255.0, size=(1, 224, 224, 3)
    ).astype(np.float32)
    sample = tf.keras.applications.mobilenet_v2.preprocess_input(sample_rgb.copy())
    keras_output = np.asarray(model(sample, training=False))
    onnx_output = np.asarray(session.run([output_name], {input_name: sample})[0])
    if keras_output.shape != onnx_output.shape:
        raise SystemExit(
            f"Output shape mismatch: Keras {keras_output.shape}, ONNX {onnx_output.shape}."
        )
    max_abs_diff = float(np.max(np.abs(keras_output - onnx_output)))
    if not np.allclose(keras_output, onnx_output, rtol=1e-3, atol=1e-4):
        raise SystemExit(
            f"ONNX parity check failed (maximum absolute difference {max_abs_diff:.8f})."
        )

    metadata = {
        "model": args.output.name,
        "source_model": args.model.name,
        "class_names": args.classes.name,
        "class_count": len(classes),
        "input": {"name": input_name, "shape": ["batch", 224, 224, 3], "dtype": "float32", "range": [-1, 1], "preprocessing": "MobileNetV2 preprocess_input applied by the API"},
        "output": {"name": output_name, "shape": ["batch", len(classes)], "meaning": "softmax scores; uncalibrated"},
        "opset": args.opset,
        "runtime": "ONNX Runtime CPUExecutionProvider",
        "validation": {
            "seed": 42,
            "max_absolute_difference": max_abs_diff,
            "allclose_rtol": 1e-3,
            "allclose_atol": 1e-4,
            "passed": True,
        },
        "sha256": sha256_file(args.output),
        "limitations": [
            "Numerical parity on a deterministic synthetic input does not establish field accuracy.",
            "The ONNX file must be deployed with the exact class_names.json used for training.",
        ],
    }
    metadata_path = args.output.parent / "onnx_export_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Exported ONNX model: {args.output.resolve()}")
    print(f"Maximum absolute Keras/ONNX difference: {max_abs_diff:.8f}")
    print(f"Saved export metadata: {metadata_path.resolve()}")


if __name__ == "__main__":
    main()
