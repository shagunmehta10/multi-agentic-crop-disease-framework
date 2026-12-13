"""Run one real ONNX prediction using the deployed public model artifact and pinned smoke dataset."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault(
    "CROP_DISEASE_MODEL_BASE_URL",
    "https://br-curly-bar-biw8ogw7.storage.c-5.ap-southeast-1.aws.neon.tech/agromultiagent-models/models",
)

from crop_disease.agents.vision import (  # noqa: E402
    _download_model_artifacts,
    _load_class_names,
    _model_paths,
    _onnx_model_path,
    _predict,
)
from crop_disease.services.image_dataset_bootstrap import (  # noqa: E402
    bootstrap_plantvillage_test_sample,
)

def main() -> None:
    _download_model_artifacts()
    model_path, class_path = _model_paths()
    onnx_path = _onnx_model_path()

    if not onnx_path.is_file() or onnx_path.stat().st_size < 1_000_000:
        raise RuntimeError("The ONNX model artifact was not downloaded correctly.")
    if not class_path.is_file():
        raise RuntimeError("The model class-name mapping was not downloaded.")

    class_names = _load_class_names(class_path)
    if len(class_names) != 38:
        raise RuntimeError(f"Expected 38 PlantVillage classes, found {len(class_names)}.")

    image_root = Path("/tmp/agromultiagent-onnx-smoke-images")
    manifest = bootstrap_plantvillage_test_sample(
        image_root, class_names, limit=1
    )
    selected = manifest.get("selected_files") or []
    if not selected:
        raise RuntimeError("The pinned PlantVillage test sample returned no image.")

    label, score = _predict(selected[0], model_path, class_path)
    if label not in class_names:
        raise RuntimeError("ONNX inference returned a label outside the model mapping.")
    if not 0.0 <= score <= 1.0:
        raise RuntimeError("ONNX inference returned an invalid score.")

    print(
        "REAL ONNX SMOKE TEST PASSED: "
        f"label={label}; score={score:.4f}; "
        f"classes={len(class_names)}; dataset={manifest['dataset']}@{manifest['revision']}"
    )

if __name__ == "__main__":
    main()
