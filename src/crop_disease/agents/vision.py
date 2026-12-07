"""Vision agent backed by a locally trained MobileNetV2 classifier."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from crop_disease.state import CropWorkflowState

DEFAULT_MODEL_PATH = Path("models/plant_disease_mobilenetv2.keras")
CONFIDENCE_THRESHOLD = 0.55


def _model_paths() -> tuple[Path, Path]:
    model_path = Path(os.getenv("CROP_DISEASE_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    class_path = Path(os.getenv("CROP_DISEASE_CLASS_NAMES_PATH", str(model_path.parent / "class_names.json")))
    return model_path, class_path


def _split_class_name(label: str) -> tuple[str, str]:
    parts = label.split("___", maxsplit=1)
    return (parts[0].replace("_", " "), parts[1].replace("_", " ") if len(parts) > 1 else "Unknown")


@lru_cache(maxsize=2)
def _load_model(model_path: str, modified_time: float):
    # Lazy import and cache avoid loading TensorFlow/model weights on every request.
    import tensorflow as tf
    return tf.keras.models.load_model(model_path)


def _predict(image_path: str, model_path: Path, class_path: Path) -> tuple[str, float]:
    import numpy as np
    from PIL import Image

    class_names = json.loads(class_path.read_text(encoding="utf-8"))
    if (
        not isinstance(class_names, list)
        or not class_names
        or not all(isinstance(x, str) and x.strip() for x in class_names)
        or len(set(class_names)) != len(class_names)
    ):
        raise ValueError("Class-name file must contain unique, non-empty class-name strings.")

    model = _load_model(str(model_path), model_path.stat().st_mtime)
    with Image.open(image_path) as source:
        image = source.convert("RGB").resize((224, 224))
        batch = np.asarray(image, dtype=np.float32)[None, ...]
    batch = model_preprocess(batch)
    outputs = np.asarray(model.predict(batch, verbose=0))
    if outputs.ndim != 2 or outputs.shape[0] != 1:
        raise ValueError("Model must return one two-dimensional prediction row per image.")
    scores = outputs[0]
    if len(scores) != len(class_names):
        raise ValueError("Model output count does not match the class-name file.")
    if not np.isfinite(scores).all():
        raise ValueError("Model returned non-finite prediction scores.")
    if np.any(scores < 0) or np.any(scores > 1) or not np.isclose(float(scores.sum()), 1.0, atol=1e-3):
        raise ValueError("Model output is not a valid softmax score vector.")
    best_index = int(np.argmax(scores))
    return class_names[best_index], float(scores[best_index])


def model_preprocess(batch):
    import tensorflow as tf
    return tf.keras.applications.mobilenet_v2.preprocess_input(batch)


def vision_agent(state: CropWorkflowState) -> CropWorkflowState:
    image_path = state.get("image_path")
    if not image_path:
        return {"status": "awaiting_image", "messages": ["Upload a leaf image to begin diagnosis."]}

    model_path, class_path = _model_paths()
    if not model_path.is_file() or not class_path.is_file():
        return {
            "status": "vision_model_not_configured",
            "messages": ["Image received, but the trained model or class-name file is missing. No disease prediction was generated."],
        }

    try:
        label, confidence = _predict(image_path, model_path, class_path)
    except Exception as exc:
        return {"status": "vision_inference_failed", "messages": [f"Vision inference failed: {type(exc).__name__}."]}

    crop, disease = _split_class_name(label)
    if not 0.0 <= confidence <= 1.0:
        return {"status": "vision_inference_failed", "messages": ["Vision model returned an invalid confidence score."]}
    if confidence < CONFIDENCE_THRESHOLD:
        return {
            "status": "low_confidence_review",
            "messages": [f"Model confidence is {confidence:.1%}; request expert review rather than issuing a diagnosis."],
        }

    requested_crop = state.get("crop_name")
    if requested_crop and requested_crop.strip().casefold() != crop.casefold():
        return {
            "status": "crop_mismatch_review",
            "messages": [
                f"The model's crop label ({crop}) does not match the supplied crop ({requested_crop}).",
                "No downstream treatment recommendation was generated; verify the crop and image.",
            ],
        }

    diagnosis = {
        "class_name": label,
        "crop": crop,
        "disease": disease,
        "confidence": round(confidence, 4),
        "score_interpretation": "uncalibrated_softmax_score_not_a_clinical_or_field_probability",
        "model": "MobileNetV2",
        "dataset": "PlantVillage color",
    }
    return {
        "diagnosis": diagnosis,
        "status": "diagnosis_generated",
        "messages": [f"Vision model prediction: {crop} — {disease} ({confidence:.1%} confidence)."],
    }
