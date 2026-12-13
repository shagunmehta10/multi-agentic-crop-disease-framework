"""Vision agent for existing dataset images, backed by MobileNetV2 classifier.

TensorFlow/Keras remains the training and local-development format. Production
can use an exported ONNX copy to avoid loading the full TensorFlow runtime on a
small web-service instance. Both paths share identical RGB resize and
MobileNetV2 [-1, 1] preprocessing.
"""
from __future__ import annotations

import json
from io import BytesIO
import os
from functools import lru_cache
from tempfile import NamedTemporaryFile

import httpx
from pathlib import Path

import numpy as np

from crop_disease.state import CropWorkflowState

DEFAULT_MODEL_PATH = Path("models/plant_disease_mobilenetv2.keras")
DEFAULT_ONNX_MODEL_PATH = Path("models/plant_disease_mobilenetv2.onnx")
CONFIDENCE_THRESHOLD = 0.55


def _model_cache_dir() -> Path:
    return Path(os.getenv("CROP_DISEASE_MODEL_CACHE_DIR", "/tmp/agromultiagent-models"))


def _model_paths() -> tuple[Path, Path]:
    model_path = Path(os.getenv("CROP_DISEASE_MODEL_PATH", str(DEFAULT_MODEL_PATH)))
    default_class_path = (
        _model_cache_dir() / "class_names.json"
        if os.getenv("CROP_DISEASE_MODEL_BASE_URL")
        else model_path.parent / "class_names.json"
    )
    class_path = Path(os.getenv("CROP_DISEASE_CLASS_NAMES_PATH", str(default_class_path)))
    return model_path, class_path


def _onnx_model_path() -> Path:
    default_path = (
        _model_cache_dir() / "plant_disease_mobilenetv2.onnx"
        if os.getenv("CROP_DISEASE_MODEL_BASE_URL")
        else DEFAULT_ONNX_MODEL_PATH
    )
    return Path(os.getenv("CROP_DISEASE_ONNX_MODEL_PATH", str(default_path)))


def _download_model_artifacts() -> None:
    """Download versioned model artifacts with bounded-memory streaming and retries."""
    import time

    base_url = os.getenv("CROP_DISEASE_MODEL_BASE_URL", "").strip().rstrip("/")
    if not base_url:
        return

    onnx_path = _onnx_model_path()
    _, class_path = _model_paths()
    artifacts = (
        (f"{base_url}/plant_disease_mobilenetv2.onnx", onnx_path, 100 * 1024 * 1024),
        (f"{base_url}/class_names.json", class_path, 1024 * 1024),
    )
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    class_path.parent.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=httpx.Timeout(90.0, connect=15.0), follow_redirects=True) as client:
        for url, target, max_bytes in artifacts:
            if target.is_file() and target.stat().st_size > 0:
                continue
            last_error = None
            for attempt in range(3):
                temporary = None
                try:
                    with client.stream("GET", url) as response:
                        response.raise_for_status()
                        content_length = response.headers.get("content-length")
                        if content_length and int(content_length) > max_bytes:
                            raise ValueError(f"Model artifact exceeds the allowed size: {target.name}")
                        total = 0
                        with NamedTemporaryFile(
                            dir=target.parent, prefix=f".{target.name}.",
                            delete=False,
                        ) as temp:
                            temporary = Path(temp.name)
                            for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                                total += len(chunk)
                                if total > max_bytes:
                                    raise ValueError(
                                        f"Model artifact exceeds the allowed size: {target.name}"
                                    )
                                temp.write(chunk)
                    if total == 0:
                        raise ValueError(f"Downloaded model artifact is empty: {target.name}")
                    temporary.replace(target)
                    temporary = None
                    break
                except httpx.HTTPStatusError as exc:
                    last_error = exc
                    if exc.response.status_code not in {429, 500, 502, 503, 504}:
                        raise
                except (httpx.TransportError, TimeoutError) as exc:
                    last_error = exc
                finally:
                    if temporary is not None:
                        temporary.unlink(missing_ok=True)
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
            else:
                if last_error is not None:
                    raise last_error
                raise RuntimeError(f"Unable to download model artifact: {target.name}")


def _split_class_name(label: str) -> tuple[str, str]:
    parts = label.split("___", maxsplit=1)
    return (parts[0].replace("_", " "), parts[1].replace("_", " ") if len(parts) > 1 else "Unknown")


def _load_class_names(class_path: Path) -> list[str]:
    class_names = json.loads(class_path.read_text(encoding="utf-8"))
    if (
        not isinstance(class_names, list)
        or not class_names
        or not all(isinstance(x, str) and x.strip() for x in class_names)
        or len(set(class_names)) != len(class_names)
    ):
        raise ValueError("Class-name file must contain unique, non-empty class-name strings.")
    return class_names


def _validated_label(outputs, class_names: list[str]) -> tuple[str, float]:
    scores = np.asarray(outputs)
    if scores.ndim == 2 and scores.shape[0] == 1:
        scores = scores[0]
    if scores.ndim != 1:
        raise ValueError("Model must return one prediction vector for the dataset image.")
    if len(scores) != len(class_names):
        raise ValueError("Model output count does not match the class-name file.")
    if not np.isfinite(scores).all():
        raise ValueError("Model returned non-finite prediction scores.")
    if np.any(scores < 0) or np.any(scores > 1) or not np.isclose(float(scores.sum()), 1.0, atol=1e-3):
        raise ValueError("Model output is not a valid softmax score vector.")
    best_index = int(np.argmax(scores))
    return class_names[best_index], float(scores[best_index])


@lru_cache(maxsize=1)
def _load_model(model_path: str, modified_time: float):
    # Lazy import and cache avoid loading TensorFlow/model weights on every request.
    import tensorflow as tf
    return tf.keras.models.load_model(model_path, compile=False)


@lru_cache(maxsize=1)
def _load_onnx_session(model_path: str, modified_time: float):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.enable_cpu_mem_arena = False
    options.enable_mem_pattern = False
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return ort.InferenceSession(
        model_path,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def _preprocess_onnx_image(image: np.ndarray) -> np.ndarray:
    """Match tf.keras.applications.mobilenet_v2.preprocess_input exactly."""
    return (image.astype(np.float32) / 127.5) - 1.0


def _predict(image_path: str, model_path: Path, class_path: Path) -> tuple[str, float]:
    from PIL import Image

    class_names = _load_class_names(class_path)
    onnx_path = _onnx_model_path()

    image_file = Path(image_path)
    if image_file.stat().st_size > 20 * 1024 * 1024:
        raise ValueError("Dataset image exceeds the 20 MB processing limit.")
    with Image.open(image_path) as source:
        if source.width * source.height > 25_000_000:
            raise ValueError("Dataset image exceeds the 25-megapixel processing limit.")
        source.thumbnail((224, 224))
        image = source.convert("RGB").resize((224, 224))
        batch = np.asarray(image, dtype=np.float32)[None, ...]

    if onnx_path.is_file():
        session = _load_onnx_session(str(onnx_path), onnx_path.stat().st_mtime)
        input_meta = session.get_inputs()[0]
        model_input = _preprocess_onnx_image(batch)
        # Accommodate exports whose input tensor is NCHW rather than NHWC.
        shape = input_meta.shape
        if len(shape) == 4 and shape[1] == 3 and shape[-1] != 3:
            model_input = np.transpose(model_input, (0, 3, 1, 2))
        outputs = session.run(None, {input_meta.name: model_input})
        if not outputs:
            raise ValueError("ONNX model returned no outputs.")
        return _validated_label(outputs[0], class_names)

    if not model_path.is_file():
        raise FileNotFoundError("Neither an ONNX model nor a Keras model is available.")

    model = _load_model(str(model_path), model_path.stat().st_mtime)
    import tensorflow as tf
    model_input = tf.keras.applications.mobilenet_v2.preprocess_input(batch)
    outputs = model.predict(model_input, verbose=0)
    return _validated_label(outputs, class_names)



def _estimate_experimental_severity(image_source: str | bytes) -> dict:
    """Estimate possible lesion coverage after foreground segmentation; not validated."""
    method = "experimental_grabcut_leaf_and_hsv_lesion_segmentation"

    def not_estimated(reason: str) -> dict:
        return {
            "level": "unknown", "affected_area_percent": None,
            "method": method, "validated": False,
            "status": "not_estimated", "note": reason,
        }

    try:
        import cv2
        from PIL import Image

        image_input = BytesIO(image_source) if isinstance(image_source, bytes) else image_source
        with Image.open(image_input) as source:
            source.thumbnail((512, 512))
            rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
        height, width = rgb.shape[:2]
        if height < 20 or width < 20:
            return not_estimated("Image is too small for a reliable leaf-area estimate.")

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        grabcut_mask = np.zeros((height, width), dtype=np.uint8)
        background_model = np.zeros((1, 65), dtype=np.float64)
        foreground_model = np.zeros((1, 65), dtype=np.float64)
        rectangle = (1, 1, width - 2, height - 2)
        cv2.grabCut(
            bgr, grabcut_mask, rectangle, background_model, foreground_model,
            5, cv2.GC_INIT_WITH_RECT,
        )
        leaf_mask = np.isin(
            grabcut_mask, (cv2.GC_FGD, cv2.GC_PR_FGD)
        ).astype(np.uint8)

        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)

        # Keep dark pixels inside the segmented object: black-rot lesions can
        # have very low brightness and would be lost by a saturation-only mask.
        # Remove only bright, nearly-white background pixels.
        near_white_background = (saturation < 18) & (value > 170)
        leaf_mask[near_white_background] = 0
        kernel = np.ones((3, 3), dtype=np.uint8)
        leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(leaf_mask, 8)
        if count <= 1:
            return not_estimated("Leaf segmentation failed: no foreground leaf region was found.")
        largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        leaf_mask = labels == largest_label
        leaf_area = int(np.count_nonzero(leaf_mask))
        if leaf_area < 100:
            return not_estimated("Leaf segmentation failed: the detected leaf region was too small.")

        # Detect coloured lesions (red, orange, yellow and brown) plus very
        # dark brown/black regions, which are important for diseases such as
        # grape Black rot. This remains a colour heuristic, not a trained mask.
        coloured_lesions = (
            ((hue <= 35) | (hue >= 160))
            & (saturation >= 35)
            & (value >= 20)
        )
        dark_lesions = (value <= 75) & (saturation >= 12)
        near_black_lesions = (value <= 42)
        lesion_mask = (coloured_lesions | dark_lesions | near_black_lesions) & leaf_mask
        lesion_mask = cv2.morphologyEx(
            lesion_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel
        ).astype(bool)

        lesion_area = int(np.count_nonzero(lesion_mask))
        percent = round(100.0 * lesion_area / leaf_area, 2)
        level = "low" if percent < 10 else "moderate" if percent < 25 else "high"
        return {
            "level": level, "affected_area_percent": percent,
            "method": method, "validated": False,
            "status": "estimated",
            "note": (
                "Experimental estimate: foreground segmentation and colour rules "
                "mark possible lesions, including dark regions. Shadows, natural "
                "leaf colours, other objects and lighting can affect the result."
            ),
        }
    except Exception as exc:
        return not_estimated(
            f"Severity processing could not complete ({type(exc).__name__})."
        )


def vision_agent(state: CropWorkflowState) -> CropWorkflowState:
    image_path = state.get("image_path")
    if not image_path:
        return {"status": "awaiting_dataset_image", "messages": ["No image path was supplied from the configured dataset. Add approved images to the dataset folder and run the workflow."]}

    try:
        _download_model_artifacts()
    except Exception as exc:
        return {
            "status": "vision_model_download_failed",
            "messages": [f"Unable to download the configured vision model artifacts: {type(exc).__name__}."],
        }

    model_path, class_path = _model_paths()
    onnx_path = _onnx_model_path()
    if (not onnx_path.is_file() and not model_path.is_file()) or not class_path.is_file():
        return {
            "status": "vision_model_not_configured",
            "messages": ["Dataset image was found, but the trained ONNX/Keras model or class-name file is missing. No disease prediction was generated."],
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

    severity_assessment = _estimate_experimental_severity(image_path)
    diagnosis = {
        "severity_assessment": severity_assessment,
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
