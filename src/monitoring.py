import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from typing import Any

from src.config import LOG_DIR, MONITORING_DB_PATH


def _connect() -> sqlite3.Connection:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(MONITORING_DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS activity (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            event_type TEXT NOT NULL,
            success INTEGER NOT NULL,
            predicted_class TEXT,
            confidence REAL,
            duration_ms REAL,
            details TEXT NOT NULL DEFAULT '{}'
        )
        """
    )
    return connection


def record_event(
    event_type: str,
    *,
    success: bool,
    predicted_class: str | None = None,
    confidence: float | None = None,
    duration_ms: float | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    """Persist metadata only; uploaded file contents and filenames are never stored."""
    with closing(_connect()) as connection:
        connection.execute(
            """
            INSERT INTO activity
                (created_at, event_type, success, predicted_class, confidence, duration_ms, details)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                event_type,
                int(success),
                predicted_class,
                confidence,
                duration_ms,
                json.dumps(details or {}, separators=(",", ":")),
            ),
        )
        connection.commit()


def get_summary() -> dict[str, int]:
    with closing(_connect()) as connection:
        row = connection.execute(
            """
            SELECT
                COUNT(*) AS total_events,
                SUM(CASE WHEN event_type = 'prediction' AND success = 1 THEN 1 ELSE 0 END)
                    AS predictions,
                SUM(CASE WHEN event_type = 'retraining' THEN 1 ELSE 0 END)
                    AS retraining_operations,
                SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END) AS errors
            FROM activity
            """
        ).fetchone()
    return {key: int(row[key] or 0) for key in row.keys()}


def get_recent_events(limit: int = 50) -> list[dict[str, Any]]:
    if limit < 1 or limit > 500:
        raise ValueError("limit must be between 1 and 500")
    with closing(_connect()) as connection:
        rows = connection.execute(
            """
            SELECT id, created_at, event_type, success, predicted_class,
                   confidence, duration_ms, details
            FROM activity
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [
        {
            "id": row["id"],
            "created_at": row["created_at"],
            "event_type": row["event_type"],
            "success": bool(row["success"]),
            "predicted_class": row["predicted_class"],
            "confidence": row["confidence"],
            "duration_ms": row["duration_ms"],
            "details": json.loads(row["details"]),
        }
        for row in rows
    ]
