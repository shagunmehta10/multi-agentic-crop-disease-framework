"""OpenCV-based capture quality checks for leaf photographs."""
from __future__ import annotations
from typing import Any
import cv2
import numpy as np

def analyze_leaf_image(content: bytes) -> dict[str, Any]:
    """Return focus/exposure indicators, not disease or severity predictions."""
    encoded = np.frombuffer(content, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError("OpenCV could not decode the uploaded image.")
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    focus = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    warnings = []
    if focus < 35:
        warnings.append("Image may be out of focus; retake with the leaf held steady.")
    if brightness < 45:
        warnings.append("Image is dark; use even natural light.")
    elif brightness > 220:
        warnings.append("Image may be overexposed; avoid direct glare.")
    if contrast < 18:
        warnings.append("Image has low contrast; use a plain background.")
    return {
        "processor": "OpenCV", "width": int(width), "height": int(height),
        "focus_score_laplacian_variance": round(focus, 2),
        "mean_brightness_0_255": round(brightness, 2),
        "contrast_stddev_0_255": round(contrast, 2),
        "quality_warnings": warnings,
        "interpretation": "Capture-quality indicators only; not disease detection or grading.",
    }
