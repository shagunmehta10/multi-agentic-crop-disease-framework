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
        connection.execute("""
            CREATE TABLE IF NOT EXISTS case_images (
                case_id TEXT PRIMARY KEY REFERENCES diagnosis_cases(id) ON DELETE CASCADE,
                media_type TEXT NOT NULL,
                image_bytes BYTEA NOT NULL
            )
        """ if postgres else """
            CREATE TABLE IF NOT EXISTS case_images (
                case_id TEXT PRIMARY KEY REFERENCES diagnosis_cases(id) ON DELETE CASCADE,
                media_type TEXT NOT NULL,
                image_bytes BLOB NOT NULL
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS case_observations (
                id TEXT PRIMARY KEY,
                case_id TEXT NOT NULL REFERENCES diagnosis_cases(id) ON DELETE CASCADE,
                observation_type TEXT NOT NULL,
                observed_at TIMESTAMPTZ NOT NULL,
                timezone_name TEXT,
                latitude DOUBLE PRECISION,
                longitude DOUBLE PRECISION,
                image_quality JSONB NOT NULL,
                image_bytes BYTEA NOT NULL
            )
        """ if postgres else """
            CREATE TABLE IF NOT EXISTS case_observations (
                id TEXT PRIMARY KEY,
                case_id TEXT NOT NULL REFERENCES diagnosis_cases(id) ON DELETE CASCADE,
                observation_type TEXT NOT NULL,
                observed_at TEXT NOT NULL,
                timezone_name TEXT,
                latitude REAL,
                longitude REAL,
                image_quality TEXT NOT NULL,
                image_bytes BLOB NOT NULL
            )
        """)
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_case_observations_case "
            "ON case_observations(case_id, observed_at)"
        )
        connection.execute("""
            CREATE TABLE IF NOT EXISTS case_feedback (
                id TEXT PRIMARY KEY,
                case_id TEXT NOT NULL REFERENCES diagnosis_cases(id) ON DELETE CASCADE,
                observed_on DATE NOT NULL,
                reported_trend TEXT NOT NULL,
                notes TEXT,
                created_at TIMESTAMPTZ NOT NULL
            )
        """ if postgres else """
            CREATE TABLE IF NOT EXISTS case_feedback (
                id TEXT PRIMARY KEY,
                case_id TEXT NOT NULL REFERENCES diagnosis_cases(id) ON DELETE CASCADE,
                observed_on TEXT NOT NULL,
                reported_trend TEXT NOT NULL,
                notes TEXT,
                created_at TEXT NOT NULL
            )
        """)
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_case_feedback_case "
            "ON case_feedback(case_id, created_at)"
        )



def list_processed_dataset_sources() -> set[str]:
    """Return dataset image paths already represented by saved case reports."""
    init_database()
    with _connect() as connection:
        rows = connection.execute("SELECT report_json FROM diagnosis_cases").fetchall()
    processed: set[str] = set()
    for row in rows:
        report = row["report_json"]
        if isinstance(report, str):
            try:
                report = json.loads(report)
            except json.JSONDecodeError:
                continue
        if not isinstance(report, dict):
            continue
        # Failed model downloads/inference attempts must remain retryable after
        # model artifacts or input files are repaired.
        diagnosis = report.get("diagnosis")
        if not isinstance(diagnosis, dict) or not diagnosis.get("crop") or not diagnosis.get("disease"):
            continue
        context = report.get("context")
        source = context.get("dataset_source") if isinstance(context, dict) else None
        if isinstance(source, str) and source.strip():
            processed.add(os.path.normcase(os.path.abspath(source.strip())))
    return processed


def save_case(report: dict[str, Any], *, crop: str | None = None,
              location: str | None = None, image_bytes: bytes | None = None) -> dict[str, Any]:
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
    report_value = __import__("psycopg.types.json", fromlist=["Jsonb"]).Jsonb(report) if postgres else json.dumps(report, ensure_ascii=False)
    with _connect() as connection:
        connection.execute(
            f"""INSERT INTO diagnosis_cases
                (id, created_at, crop, disease, location, status, report_json)
                VALUES ({placeholder}, {placeholder}, {placeholder}, {placeholder},
                        {placeholder}, {placeholder}, {placeholder})""",
            (*values, report_value),
        )
    if image_bytes:
        source = (report.get("context") or {}).get("dataset_source")
        import mimetypes
        media_type = mimetypes.guess_type(source)[0] if isinstance(source, str) else None
        save_case_image(case["id"], image_bytes, media_type or "image/jpeg")
    return case


def save_case_image(case_id: str, image_bytes: bytes, media_type: str) -> None:
    """Persist a report image alongside its durable case record."""
    if not image_bytes:
        raise ValueError("Image content is empty.")
    init_database()
    placeholder = "%s" if _database_url() else "?"
    with _connect() as connection:
        connection.execute(
            f"""INSERT INTO case_images (case_id, media_type, image_bytes)
                VALUES ({placeholder}, {placeholder}, {placeholder})
                ON CONFLICT(case_id) DO UPDATE SET
                    media_type = excluded.media_type,
                    image_bytes = excluded.image_bytes""",
            (case_id, media_type, image_bytes),
        )


def get_case_image(case_id: str) -> tuple[bytes, str] | None:
    """Read a report image from durable database storage."""
    init_database()
    placeholder = "%s" if _database_url() else "?"
    with _connect() as connection:
        row = connection.execute(
            f"SELECT image_bytes, media_type FROM case_images WHERE case_id = {placeholder}",
            (case_id,),
        ).fetchone()
    if row is None:
        return None
    return bytes(row["image_bytes"]), str(row["media_type"])


def save_case_observation(
    case_id: str, *, image_bytes: bytes, image_quality: dict[str, Any],
    observation_type: str, observed_at: datetime, timezone_name: str | None = None,
    latitude: float | None = None, longitude: float | None = None,
) -> dict[str, Any]:
    if observation_type not in {"baseline", "follow_up"}:
        raise ValueError("Unsupported observation type.")
    init_database()
    postgres = _database_url() is not None
    placeholder = "%s" if postgres else "?"
    observation_id = str(uuid.uuid4())
    quality_value = __import__("psycopg.types.json", fromlist=["Jsonb"]).Jsonb(image_quality) if postgres else json.dumps(image_quality)
    timestamp = observed_at if postgres else observed_at.isoformat()
    with _connect() as connection:
        exists = connection.execute(
            f"SELECT id FROM diagnosis_cases WHERE id = {placeholder}", (case_id,)
        ).fetchone()
        if exists is None:
            raise LookupError("Diagnosis case not found.")
        connection.execute(
            f"""INSERT INTO case_observations
                (id, case_id, observation_type, observed_at, timezone_name,
                 latitude, longitude, image_quality, image_bytes)
                VALUES ({placeholder}, {placeholder}, {placeholder}, {placeholder},
                        {placeholder}, {placeholder}, {placeholder}, {placeholder}, {placeholder})""",
            (observation_id, case_id, observation_type, timestamp, timezone_name,
             latitude, longitude, quality_value, image_bytes),
        )
    return {
        "id": observation_id, "case_id": case_id, "observation_type": observation_type,
        "observed_at": observed_at.isoformat(), "timezone": timezone_name,
        "latitude": latitude, "longitude": longitude, "image_quality": image_quality,
    }


def list_case_observations(case_id: str) -> list[dict[str, Any]]:
    init_database()
    placeholder = "%s" if _database_url() else "?"
    with _connect() as connection:
        rows = connection.execute(
            f"""SELECT id, case_id, observation_type, observed_at, timezone_name,
                       latitude, longitude, image_quality
                FROM case_observations WHERE case_id = {placeholder}
                ORDER BY observed_at ASC""",
            (case_id,),
        ).fetchall()
    result = [dict(row) for row in rows]
    for row in result:
        if isinstance(row.get("observed_at"), datetime):
            row["observed_at"] = row["observed_at"].isoformat()
        quality = row.get("image_quality")
        if isinstance(quality, str):
            row["image_quality"] = json.loads(quality)
    return result


def get_observation_image(case_id: str, observation_id: str) -> tuple[bytes, str] | None:
    init_database()
    placeholder = "%s" if _database_url() else "?"
    with _connect() as connection:
        row = connection.execute(
            f"""SELECT image_bytes, observation_type FROM case_observations
                WHERE case_id = {placeholder} AND id = {placeholder}""",
            (case_id, observation_id),
        ).fetchone()
    if row is None:
        return None
    return bytes(row["image_bytes"]), str(row["observation_type"])



def save_case_feedback(case_id: str, *, observed_on: str, reported_trend: str, notes: str | None = None) -> dict[str, Any]:
    init_database()
    postgres = _database_url() is not None
    placeholder = "%s" if postgres else "?"
    feedback_id = str(uuid.uuid4())
    created = datetime.now(timezone.utc)
    with _connect() as connection:
        exists = connection.execute(
            f"SELECT id FROM diagnosis_cases WHERE id = {placeholder}", (case_id,)
        ).fetchone()
        if exists is None:
            raise LookupError("Diagnosis case not found.")
        connection.execute(
            f"""INSERT INTO case_feedback
                (id, case_id, observed_on, reported_trend, notes, created_at)
                VALUES ({placeholder}, {placeholder}, {placeholder}, {placeholder}, {placeholder}, {placeholder})""",
            (feedback_id, case_id, observed_on, reported_trend, notes,
             created if postgres else created.isoformat()),
        )
    return {
        "id": feedback_id, "case_id": case_id, "observed_on": observed_on,
        "reported_trend": reported_trend, "notes": notes, "created_at": created.isoformat(),
        "source": "farmer_reported",
    }


def list_case_feedback(case_id: str) -> list[dict[str, Any]]:
    init_database()
    placeholder = "%s" if _database_url() else "?"
    with _connect() as connection:
        rows = connection.execute(
            f"""SELECT id, case_id, observed_on, reported_trend, notes, created_at
                FROM case_feedback WHERE case_id = {placeholder} ORDER BY created_at ASC""",
            (case_id,),
        ).fetchall()
    result = [dict(row) for row in rows]
    for row in result:
        if isinstance(row.get("created_at"), datetime):
            row["created_at"] = row["created_at"].isoformat()
        row["source"] = "farmer_reported"
    return result


def update_case_report(case_id: str, report: dict[str, Any], status: str) -> None:
    init_database()
    postgres = _database_url() is not None
    placeholder = "%s" if postgres else "?"
    report_value = __import__("psycopg.types.json", fromlist=["Jsonb"]).Jsonb(report) if postgres else json.dumps(report, ensure_ascii=False)
    with _connect() as connection:
        connection.execute(
            f"UPDATE diagnosis_cases SET status = {placeholder}, report_json = {placeholder} WHERE id = {placeholder}",
            (status, report_value, case_id),
        )


def list_cases(limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
    init_database()
    placeholder = "%s" if _database_url() else "?"
    with _connect() as connection:
        rows = connection.execute(
            f"""SELECT id, created_at, crop, disease, location, status
                FROM diagnosis_cases ORDER BY created_at DESC LIMIT {placeholder} OFFSET {placeholder}""",
            (max(1, min(limit, 101)), max(0, offset)),
        ).fetchall()
    result = [dict(row) for row in rows]
    for row in result:
        if isinstance(row.get("created_at"), datetime):
            row["created_at"] = row["created_at"].isoformat()
    return result



def count_cases() -> int:
    """Return the total number of saved reports independently of pagination."""
    init_database()
    with _connect() as connection:
        row = connection.execute("SELECT COUNT(*) AS total FROM diagnosis_cases").fetchone()
    return int(row["total"] if row else 0)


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
    result["observations"] = list_case_observations(case_id)
    result["feedback"] = list_case_feedback(case_id)
    return result


def database_is_connected() -> bool:
    """Return whether the configured database can initialize and answer a query."""
    try:
        init_database()
        with _connect() as connection:
            connection.execute("SELECT 1").fetchone()
        return True
    except Exception:
        # Do not leak connection strings or provider errors through public API responses.
        return False


def database_backend() -> str:
    """Return the configured storage type without exposing its connection details."""
    return "postgresql" if _database_url() else "sqlite"
