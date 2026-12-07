"""Vision agent backed by a locally trained MobileNetV2 classifier.

The model is loaded only when configured and present. Missing model files never
produce a fabricated diagnosis.
"""
from __future__ import annotations

import json
import os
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


def _predict(image_path: str, model_path: Path, class_path: Path) -> tuple[str, float]:
    # Lazy import keeps the API and tests usable before the optional ML stack is installed.
    import numpy as np
    import tensorflow as tf
    from PIL import Image

    model = tf.keras.models.load_model(model_path)
    class_names = json.loads(class_path.read_text(encoding="utf-8"))
    with Image.open(image_path) as source:
        image = source.convert("RGB").resize((224, 224))
        batch = np.asarray(image, dtype=np.float32)[None, ...]
    batch = tf.keras.applications.mobilenet_v2.preprocess_input(batch)
    probabilities = model.predict(batch, verbose=0)[0]
    best_index = int(np.argmax(probabilities))
    return class_names[best_index], float(probabilities[best_index])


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
    except Exception as exc:  # Return a safe error state; never turn an inference failure into a diagnosis.
        return {"status": "vision_inference_failed", "messages": [f"Vision inference failed: {type(exc).__name__}."]}

    crop, disease = _split_class_name(label)
    if confidence < CONFIDENCE_THRESHOLD:
        return {
            "status": "low_confidence_review",
            "messages": [f"Model confidence is {confidence:.1%}; request expert review rather than issuing a diagnosis."],
        }

    diagnosis = {
        "class_name": label,
        "crop": crop,
        "disease": disease,
        "confidence": round(confidence, 4),
        "model": "MobileNetV2",
        "dataset": "PlantVillage color",
    }
    return {
        "diagnosis": diagnosis,
        "status": "diagnosis_generated",
        "messages": [f"Vision model prediction: {crop} — {disease} ({confidence:.1%} confidence)."],
    }
