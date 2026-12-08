"""Discover and summarize approved crop-disease tabular datasets.

This module deliberately does not infer missing soil/weather values or join
unrelated datasets. It reads CSV/JSON files from a configured local directory.
"""
from __future__ import annotations

import csv
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_DATASET_DIR = Path(os.getenv("CROP_DISEASE_DATASET_DIR", "data/datasets"))
MAX_FILES = 200
MAX_ROWS_PER_FILE = 250_000

ALIASES = {
    "crop": ("crop", "crop_name", "plant", "plant_name", "host"),
    "disease": ("disease", "disease_name", "label", "class", "diagnosis", "target"),
    "date": ("date", "observation_date", "sample_date", "timestamp", "observed_at"),
    "location": ("location", "region", "district", "state", "country", "site"),
    "temperature": ("temperature", "temperature_c", "temp", "temp_c", "tmean"),
    "humidity": ("humidity", "relative_humidity", "rh", "humidity_percent"),
    "rainfall": ("rainfall", "precipitation", "rain_mm", "precipitation_mm"),
    "soil_ph": ("soil_ph", "ph", "soilph"),
    "soil_moisture": ("soil_moisture", "moisture", "soil_water_content"),
    "soil_type": ("soil_type", "soil_class", "texture"),
    "nitrogen": ("nitrogen", "soil_n", "n"),
    "phosphorus": ("phosphorus", "soil_p", "p"),
    "potassium": ("potassium", "soil_k", "k"),
}

def _normalise_key(value: str) -> str:
    return "".join(ch for ch in str(value).strip().lower() if ch.isalnum())

def _field_map(headers: list[str]) -> dict[str, str]:
    lookup = {_normalise_key(h): h for h in headers}
    result = {}
    for field, candidates in ALIASES.items():
        for candidate in candidates:
            key = _normalise_key(candidate)
            if key in lookup:
                result[field] = lookup[key]
                break
    return result

def _read_csv(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = reader.fieldnames or []
        rows = []
        for index, row in enumerate(reader):
            if index >= MAX_ROWS_PER_FILE:
                break
            rows.append(dict(row))
    return rows, headers

def _read_json(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        for key in ("data", "records", "observations", "items"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        raise ValueError("JSON must contain a list of records.")
    rows = [item for item in data[:MAX_ROWS_PER_FILE] if isinstance(item, dict)]
    headers = list(dict.fromkeys(key for row in rows[:100] for key in row))
    return rows, headers

def _safe_value(row: dict[str, Any], source_key: str | None) -> Any:
    if not source_key:
        return None
    value = row.get(source_key)
    if value is None:
        return None
    value = str(value).strip()
    return value if value and value.lower() not in {"na", "n/a", "null", "none", "unknown", "-"} else None

def inspect_dataset_directory(root: str | Path | None = None) -> dict[str, Any]:
    """Return file-level metadata and schema coverage without changing source files."""
    directory = Path(root) if root else DEFAULT_DATASET_DIR
    if not directory.exists():
        return {"directory": str(directory), "available": False, "datasets": [], "total_files": 0,
                "message": "No dataset folder found yet. Add approved CSV or JSON files to this folder."}
    files = sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".json"} and p.name.lower() != "registry.json")
    datasets = []
    for path in files[:MAX_FILES]:
        try:
            rows, headers = _read_csv(path) if path.suffix.lower() == ".csv" else _read_json(path)
            fields = _field_map(headers)
            crop_counts = Counter()
            disease_counts = Counter()
            for row in rows:
                crop = _safe_value(row, fields.get("crop"))
                disease = _safe_value(row, fields.get("disease"))
                if crop: crop_counts[crop] += 1
                if disease: disease_counts[disease] += 1
            datasets.append({
                "name": path.name,
                "relative_path": str(path.relative_to(directory)),
                "format": path.suffix.lower().lstrip("."),
                "rows_inspected": len(rows),
                "columns": headers,
                "mapped_fields": fields,
                "crop_count": len(crop_counts),
                "disease_count": len(disease_counts),
                "crop_examples": crop_counts.most_common(8),
                "disease_examples": disease_counts.most_common(12),
                "has_crop": "crop" in fields,
                "has_disease": "disease" in fields,
                "has_weather": any(k in fields for k in ("temperature", "humidity", "rainfall")),
                "has_soil": any(k in fields for k in ("soil_ph", "soil_moisture", "soil_type", "nitrogen", "phosphorus", "potassium")),
                "status": "usable_for_disease_analysis" if "crop" in fields and "disease" in fields else "schema_review_required",
            })
        except Exception as exc:
            datasets.append({"name": path.name, "relative_path": str(path.relative_to(directory)),
                             "format": path.suffix.lower().lstrip("."), "status": "read_error",
                             "error": type(exc).__name__})
    return {"directory": str(directory), "available": True, "datasets": datasets,
            "total_files": len(files), "files_listed": min(len(files), MAX_FILES),
            "message": "Dataset files are inspected locally. Missing columns are not fabricated."}

def analyse_datasets(root: str | Path | None = None) -> dict[str, Any]:
    """Aggregate observed crop/disease rows and report environmental field coverage."""
    catalog = inspect_dataset_directory(root)
    summaries = []
    overall_crops = Counter()
    overall_diseases = Counter()
    usable_rows = 0
    for item in catalog["datasets"]:
        if item.get("status") != "usable_for_disease_analysis":
            continue
        path = Path(catalog["directory"]) / item["relative_path"]
        rows, headers = _read_csv(path) if path.suffix.lower() == ".csv" else _read_json(path)
        fields = _field_map(headers)
        crops, diseases = Counter(), Counter()
        for row in rows:
            crop = _safe_value(row, fields.get("crop"))
            disease = _safe_value(row, fields.get("disease"))
            if crop and disease:
                crops[crop] += 1
                diseases[disease] += 1
        count = sum(crops.values())
        usable_rows += count
        overall_crops.update(crops)
        overall_diseases.update(diseases)
        summaries.append({"dataset": item["name"], "records_with_crop_and_disease": count,
                          "crops": dict(crops), "diseases": dict(diseases),
                          "environment_fields": [f for f in ("temperature", "humidity", "rainfall", "soil_ph",
                            "soil_moisture", "soil_type", "nitrogen", "phosphorus", "potassium") if f in fields],
                          "date_field_available": "date" in fields,
                          "location_field_available": "location" in fields})
    return {
        "status": "analysis_complete" if summaries else "no_usable_datasets",
        "total_datasets": len(catalog["datasets"]),
        "usable_datasets": len(summaries),
        "records_with_crop_and_disease": usable_rows,
        "crop_count": len(overall_crops),
        "disease_label_count": len(overall_diseases),
        "top_crops": overall_crops.most_common(15),
        "top_diseases": overall_diseases.most_common(15),
        "datasets": summaries,
        "limitations": [
            "Counts describe the supplied files only, not all crops or all known diseases.",
            "This is descriptive dataset analysis, not a validated disease forecast.",
            "Weather and soil fields are reported only when present in the same source record.",
            "Separate datasets are not joined without matching location and time identifiers."
        ]
    }
