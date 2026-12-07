"""Small SQLite persistence layer for diagnosis case history."""
from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("data/crop_disease.db")


def database_path() -> Path:
    return Path(os.getenv("CROP_DISEASE_DB_PATH", str(DEFAULT_DB_PATH)))


def _connect() -> sqlite3.Connection:
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def init_database() -> None:
    with _connect() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS diagnosis_cases (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                crop TEXT,
                disease TEXT,
                location TEXT,
                status TEXT NOT NULL,
                report_json TEXT NOT NULL
            )
        """)
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_diagnosis_cases_created_at "
            "ON diagnosis_cases(created_at DESC)"
        )


def save_case(report: dict[str, Any], *, crop: str | None = None,
              location: str | None = None) -> dict[str, Any]:
    init_database()
    diagnosis = report.get("diagnosis") or {}
    case = {
        "id": str(uuid.uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "crop": crop or diagnosis.get("crop"),
        "disease": diagnosis.get("disease"),
        "location": location,
        "status": str(report.get("status", "unknown")),
        "report": report,
    }
    with _connect() as connection:
        connection.execute(
            """INSERT INTO diagnosis_cases
               (id, created_at, crop, disease, location, status, report_json)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (case["id"], case["created_at"], case["crop"], case["disease"],
             case["location"], case["status"],
             json.dumps(report, ensure_ascii=False)),
        )
    return case


def list_cases(limit: int = 50) -> list[dict[str, Any]]:
    init_database()
    with _connect() as connection:
        rows = connection.execute(
            """SELECT id, created_at, crop, disease, location, status
               FROM diagnosis_cases ORDER BY created_at DESC LIMIT ?""",
            (max(1, min(limit, 100)),),
        ).fetchall()
    return [dict(row) for row in rows]


def get_case(case_id: str) -> dict[str, Any] | None:
    init_database()
    with _connect() as connection:
        row = connection.execute(
            "SELECT * FROM diagnosis_cases WHERE id = ?", (case_id,)
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    result["report"] = json.loads(result.pop("report_json"))
    return result
