"""Create unique, machine-readable experiment manifests with input/output provenance."""
from __future__ import annotations

import json
import os
import platform
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def create_experiment_manifest(
    *,
    task: str,
    inputs: dict[str, Any],
    parameters: dict[str, Any],
    artifacts: dict[str, str | Path],
    output_dir: str | Path,
    environment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a unique run manifest; inputs should contain stable dataset/model hashes."""
    if not task.strip():
        raise ValueError("experiment_task_must_not_be_empty")
    if not isinstance(inputs, dict) or not inputs:
        raise ValueError("experiment_inputs_must_be_a_non_empty_object")
    if not isinstance(parameters, dict):
        raise ValueError("experiment_parameters_must_be_an_object")

    artifact_records: dict[str, dict[str, Any]] = {}
    for name, raw_path in artifacts.items():
        path = Path(raw_path).resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"experiment_artifact_not_a_file:{name}")
        import hashlib

        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        artifact_records[name] = {
            "path": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": digest.hexdigest(),
        }

    manifest = {
        "schema_version": "1.0",
        "run_id": str(uuid.uuid4()),
        "task": task,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_revision": os.getenv("GITHUB_SHA") or os.getenv("GIT_COMMIT"),
        "inputs": inputs,
        "parameters": parameters,
        "environment": {
            "python": platform.python_version(),
            **(environment or {}),
        },
        "artifacts": artifact_records,
        "interpretation": (
            "This manifest records run provenance and artifact integrity; "
            "it does not validate dataset licensing, scientific validity, or model performance."
        ),
    }
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"experiment-{manifest['run_id']}.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    manifest["manifest_path"] = path.name
    return manifest
