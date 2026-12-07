"""Create and verify SHA-256 provenance inventories for ETH wheat experiments."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

REQUIRED_COLUMNS = {
    "sequence_id", "observation_date", "image_path", "mask_path",
    "alignment_confirmed", "mask_encoding",
}


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_dataset_file(root: Path, relative: str) -> Path:
    if not relative or Path(relative).is_absolute():
        raise ValueError("empty_or_absolute_dataset_path")
    candidate = (root / relative).resolve(strict=True)
    if not candidate.is_relative_to(root):
        raise ValueError("dataset_path_escapes_manifest_directory")
    if not candidate.is_file():
        raise ValueError("dataset_path_is_not_a_file")
    return candidate


def create_provenance_inventory(
    manifest_path: str | Path,
    output_path: str | Path,
    *,
    dataset_name: str = "ETH wheat leaf image sequences",
    dataset_version: str | None = None,
    source_doi: str | None = "10.3929/ethz-b-000739194",
    licence: str | None = "CC BY 4.0 (verify against the downloaded release)",
) -> dict[str, Any]:
    """Hash manifest and every unique image/mask file referenced by valid rows."""
    manifest = Path(manifest_path).resolve(strict=True)
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    root = manifest.parent.resolve()

    with manifest.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = sorted(REQUIRED_COLUMNS - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"Manifest is missing columns: {', '.join(missing)}")
        rows = list(reader)

    files: dict[str, dict[str, Any]] = {}
    row_errors: list[dict[str, Any]] = []
    row_file_references = 0
    for row_number, row in enumerate(rows, start=2):
        sequence_id = (row.get("sequence_id") or "").strip()
        for role, column in (("image", "image_path"), ("mask", "mask_path")):
            row_file_references += 1
            raw_path = (row.get(column) or "").strip()
            try:
                resolved = _safe_dataset_file(root, raw_path)
                relative = resolved.relative_to(root).as_posix()
                if relative not in files:
                    files[relative] = {
                        "path": relative,
                        "roles": [],
                        "size_bytes": resolved.stat().st_size,
                        "sha256": _sha256(resolved),
                    }
                if role not in files[relative]["roles"]:
                    files[relative]["roles"].append(role)
            except (ValueError, OSError) as exc:
                row_errors.append({
                    "row": row_number,
                    "sequence_id": sequence_id,
                    "role": role,
                    "path": raw_path,
                    "reason": str(exc),
                })

    inventory = {
        "schema_version": "1.0",
        "dataset": {
            "name": dataset_name,
            "version": dataset_version,
            "source_doi": source_doi,
            "licence": licence,
            "metadata_note": (
                "Dataset name, version, DOI, and licence are provenance declarations "
                "supplied by the operator; verify them against the downloaded release."
            ),
        },
        "dataset_root": str(root),
        "manifest": {
            "file": manifest.relative_to(root).as_posix(),
            "sha256": _sha256(manifest),
            "size_bytes": manifest.stat().st_size,
            "input_rows": len(rows),
        },
        "accounting": {
            "file_references": row_file_references,
            "unique_files_hashed": len(files),
            "invalid_file_references": len(row_errors),
            "all_referenced_files_hashed": not row_errors,
        },
        "files": [files[key] for key in sorted(files)],
        "row_errors": row_errors,
        "limitations": [
            "A checksum establishes byte identity, not dataset authenticity, scientific correctness, or licence compliance.",
            "Only files referenced by the manifest are included; unreferenced files in the downloaded dataset are not inventoried.",
            "The manifest hash identifies the exact CSV, while each file hash identifies its current bytes.",
            "Preserve the original archive checksum and official release metadata separately when available.",
            "Do not publish this inventory if paths or metadata expose private or restricted information.",
        ],
    }
    output = Path(output_path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    return inventory


def verify_provenance_inventory(inventory_path: str | Path) -> dict[str, Any]:
    """Recompute all recorded hashes relative to the inventory file directory."""
    inventory_file = Path(inventory_path).resolve(strict=True)
    inventory = json.loads(inventory_file.read_text(encoding="utf-8"))
    if inventory.get("schema_version") != "1.0":
        raise ValueError("unsupported_provenance_inventory_schema")
    dataset_root_value = inventory.get("dataset_root")
    if not isinstance(dataset_root_value, str) or not dataset_root_value:
        raise ValueError("inventory_missing_dataset_root")
    root = Path(dataset_root_value).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("inventory_dataset_root_is_not_a_directory")

    manifest_record = inventory.get("manifest") or {}
    manifest_errors = []
    manifest_path = manifest_record.get("file")
    try:
        path = _safe_dataset_file(root, manifest_path)
        if _sha256(path) != manifest_record.get("sha256"):
            manifest_errors.append("manifest_sha256_mismatch")
        if path.stat().st_size != manifest_record.get("size_bytes"):
            manifest_errors.append("manifest_size_mismatch")
    except (ValueError, OSError, TypeError) as exc:
        manifest_errors.append(f"manifest_unavailable:{exc}")

    file_results = []
    for record in inventory.get("files", []):
        errors = []
        try:
            path = _safe_dataset_file(root, record.get("path", ""))
            if _sha256(path) != record.get("sha256"):
                errors.append("sha256_mismatch")
            if path.stat().st_size != record.get("size_bytes"):
                errors.append("size_mismatch")
        except (ValueError, OSError, TypeError) as exc:
            errors.append(f"file_unavailable:{exc}")
        file_results.append({"path": record.get("path"), "valid": not errors, "errors": errors})

    invalid_files = sum(not item["valid"] for item in file_results)
    return {
        "status": "verified" if not manifest_errors and invalid_files == 0 else "verification_failed",
        "manifest_valid": not manifest_errors,
        "manifest_errors": manifest_errors,
        "files_checked": len(file_results),
        "files_valid": len(file_results) - invalid_files,
        "files_invalid": invalid_files,
        "file_results": file_results,
        "limitations": [
            "Verification checks byte-level identity against this inventory only; it does not authenticate the inventory author or dataset source."
        ],
    }
