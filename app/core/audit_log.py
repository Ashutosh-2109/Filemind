"""Persistent SQLite audit log for filesystem inspections, approvals, and mutations."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class AuditEntry:
    """Single immutable audit record read from SQLite."""

    id: int
    timestamp_utc: str
    actor: str
    operation: str
    source_path: str
    destination_path: str | None
    approval_status: str
    outcome: str
    details: dict[str, Any]


class AuditLogger:
    """Appends structured audit events into SQLite (WAL mode) for traceability."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.database_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    destination_path TEXT,
                    approval_status TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}'
                );
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_log_timestamp ON audit_log(timestamp_utc DESC);"
            )

    def log_event(
        self,
        *,
        operation: str,
        source_path: str | Path,
        approval_status: str,
        outcome: str,
        actor: str = "agent",
        destination_path: str | Path | None = None,
        details: dict[str, Any] | None = None,
    ) -> int:
        """Persist an audit event and return its assigned row ID."""
        ts = datetime.now(timezone.utc).isoformat()
        src = str(source_path)
        dst = str(destination_path) if destination_path is not None else None
        payload = json.dumps(details or {}, ensure_ascii=False)

        with self._transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO audit_log (
                    timestamp_utc, actor, operation, source_path, destination_path,
                    approval_status, outcome, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (ts, actor, operation, src, dst, approval_status, outcome, payload),
            )
            return int(cursor.lastrowid)

    def list_recent(self, limit: int = 50) -> list[AuditEntry]:
        """Return most recent audit entries newest-first."""
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT id, timestamp_utc, actor, operation, source_path,
                       destination_path, approval_status, outcome, details_json
                FROM audit_log
                ORDER BY id DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()

        return [
            AuditEntry(
                id=int(r["id"]),
                timestamp_utc=str(r["timestamp_utc"]),
                actor=str(r["actor"]),
                operation=str(r["operation"]),
                source_path=str(r["source_path"]),
                destination_path=str(r["destination_path"]) if r["destination_path"] else None,
                approval_status=str(r["approval_status"]),
                outcome=str(r["outcome"]),
                details=json.loads(str(r["details_json"])),
            )
            for r in rows
        ]
