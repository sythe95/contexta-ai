import json
import os
import sqlite3
from datetime import datetime, timezone

from app.core.config import get_settings


class TrackingService:
    def __init__(self) -> None:
        settings = get_settings()
        self.db_path = settings.tracking_db_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._initialize()

    def _initialize(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS query_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    query TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    score REAL NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    prompt_version TEXT NOT NULL,
                    retries_used INTEGER NOT NULL
                )
                """
            )
            columns = {row[1] for row in conn.execute("PRAGMA table_info(query_logs)")}
            if "comparison_trace" not in columns:
                conn.execute("ALTER TABLE query_logs ADD COLUMN comparison_trace TEXT")
            conn.commit()

    def log_query(
        self,
        query: str,
        answer: str,
        score: float,
        latency_ms: int,
        prompt_version: str,
        retries_used: int,
        comparison_trace: dict | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO query_logs (created_at, query, answer, score, latency_ms, prompt_version, retries_used, comparison_trace)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (now, query, answer, score, latency_ms, prompt_version, retries_used,
                 json.dumps(comparison_trace) if comparison_trace is not None else None),
            )
            conn.commit()

    def get_logs(self, limit: int = 100) -> list[dict]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                """
                SELECT id, created_at, query, answer, score, latency_ms, prompt_version, retries_used, comparison_trace
                FROM query_logs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            )
            rows = [dict(row) for row in cursor.fetchall()]
            for row in rows:
                if row["comparison_trace"] is not None:
                    row["comparison_trace"] = json.loads(row["comparison_trace"])
            return rows

    def clear_logs(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM query_logs")
            conn.commit()

