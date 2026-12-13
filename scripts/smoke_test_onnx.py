"""Run the real three-agent workflow on one pinned PlantVillage image using the deployed ONNX artifact."""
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
)
from crop_disease.services.image_dataset_bootstrap import (  # noqa: E402
    bootstrap_plantvillage_test_sample,
)
from crop_disease.workflow import workflow  # noqa: E402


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

    result = workflow.invoke({
        "image_path": selected[0],
        "messages": [],
        "dataset_source": selected[0],
        "observation_date": None,
    })
    diagnosis = result.get("diagnosis") or {}
    report = result.get("case_report") or {}
    if not diagnosis.get("class_name") or diagnosis.get("class_name") not in class_names:
        raise RuntimeError("The Vision Agent did not return a valid class from the model mapping.")
    if not report.get("diagnosis") or not report.get("treatment"):
        raise RuntimeError("The workflow did not build a complete diagnosis and treatment report.")
    if result.get("treatment_status") not in {
        "treatment_blocked", "treatment_requires_review", "not_indicated"
    }:
        raise RuntimeError("The Treatment Agent did not return an explicit safety-gate status.")
    if report["treatment"].get("chemical_dosages_generated") is not False:
        raise RuntimeError("The report must never contain generated chemical dosages.")

    print(
        "REAL WORKFLOW SMOKE TEST PASSED: "
        f"prediction={diagnosis['class_name']}; "
        f"score={diagnosis.get('confidence', 0):.4f}; "
        f"evidence={result.get('evidence_status')}; "
        f"treatment={result.get('treatment_status')}; "
        f"report_schema={report.get('schema_version')}; "
        f"classes={len(class_names)}; "
        f"dataset={manifest['dataset']}@{manifest['revision']}"
    )


if __name__ == "__main__":
    main()
