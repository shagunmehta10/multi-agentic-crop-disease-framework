from io import BytesIO
import numpy as np
import pytest
from PIL import Image
from crop_disease.services.image_quality import analyze_leaf_image

def test_opencv_quality_metrics():
    pixels = np.random.default_rng(7).integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    result = analyze_leaf_image(buffer.getvalue())
    assert result["processor"] == "OpenCV"
    assert (result["width"], result["height"]) == (96, 96)
    assert result["focus_score_laplacian_variance"] >= 0

def test_opencv_rejects_invalid_image():
    with pytest.raises(ValueError, match="could not decode"):
        analyze_leaf_image(b"invalid")
