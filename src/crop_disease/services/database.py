"""SQLite for local development and PostgreSQL for hosted case history."""
from __future__ import annotations

import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("data/crop_disease.db")


def _database_url() -> str | None:
    value = os.getenv("DATABASE_URL", "").strip()
    return value or None


def _connect():
    url = _database_url()
    if url:
        import psycopg
        from psycopg.rows import dict_row
        return psycopg.connect(url, row_factory=dict_row)

    path = Path(os.getenv("CROP_DISEASE_DB_PATH", str(DEFAULT_DB_PATH)))
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def init_database() -> None:
    postgres = _database_url() is not None
    with _connect() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS diagnosis_cases (
                id TEXT PRIMARY KEY,
                created_at TIMESTAMPTZ NOT NULL,
                crop TEXT,
                disease TEXT,
                location TEXT,
                status TEXT NOT NULL,
                report_json JSONB NOT NULL
            )
        """ if postgres else """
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
    created = datetime.now(timezone.utc)
    case = {
        "id": str(uuid.uuid4()),
        "created_at": created.isoformat(),
        "crop": crop or diagnosis.get("crop"),
        "disease": diagnosis.get("disease"),
        "location": location,
        "status": str(report.get("status", "unknown")),
        "report": report,
    }
    postgres = _database_url() is not None
    placeholder = "%s" if postgres else "?"
    values = (
        case["id"], created if postgres else case["created_at"], case["crop"],
        case["disease"], case["location"], case["status"],
    )
    if postgres:
        from psycopg.types.json import Jsonb
        report_value = Jsonb(report)
    else:
        report_value = json.dumps(report, ensure_ascii=False)
    with _connect() as connection:
        connection.execute(
            f"""INSERT INTO diagnosis_cases
                (id, created_at, crop, disease, location, status, report_json)
                VALUES ({placeholder}, {placeholder}, {placeholder}, {placeholder},
                        {placeholder}, {placeholder}, {placeholder})""",
            (*values, report_value),
        )
    return case


def list_cases(limit: int = 50) -> list[dict[str, Any]]:
    init_database()
    placeholder = "%s" if _database_url() else "?"
    with _connect() as connection:
        rows = connection.execute(
            f"""SELECT id, created_at, crop, disease, location, status
                FROM diagnosis_cases ORDER BY created_at DESC LIMIT {placeholder}""",
            (max(1, min(limit, 100)),),
        ).fetchall()
    result = [dict(row) for row in rows]
    for row in result:
        if isinstance(row.get("created_at"), datetime):
            row["created_at"] = row["created_at"].isoformat()
    return result


def get_case(case_id: str) -> dict[str, Any] | None:
    init_database()
    placeholder = "%s" if _database_url() else "?"
    with _connect() as connection:
        row = connection.execute(
            f"SELECT * FROM diagnosis_cases WHERE id = {placeholder}", (case_id,)
        ).fetchone()
    if row is None:
        return None
    result = dict(row)
    report = result.pop("report_json")
    result["report"] = report if isinstance(report, dict) else json.loads(report)
    if isinstance(result.get("created_at"), datetime):
        result["created_at"] = result["created_at"].isoformat()
    return result
