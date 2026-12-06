"""Small local SQLite store for short-lived V2 review sessions.

Session contents include user-entered symptom text and must remain local. The
database is ignored by Git. Expired records are purged during store
initialization and normal access; cleanup is opportunistic, not scheduled.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE = ROOT / "data" / "runtime" / "v2_sessions.sqlite3"
SESSION_TTL_HOURS = 24


class SessionStore:
    """Persist JSON-compatible sessions locally for a limited time."""

    def __init__(self, database_path: Path | None = None) -> None:
        configured_path = os.environ.get("V2_SESSION_DATABASE")
        self.database_path = database_path or (
            Path(configured_path) if configured_path else DEFAULT_DATABASE
        )
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database_path)

    def _initialize(self) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS v2_sessions (
                    session_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                )
                """
            )
            self._purge_expired(connection)

    def _purge_expired(self, connection: sqlite3.Connection) -> None:
        now = datetime.now(timezone.utc).isoformat()
        connection.execute("DELETE FROM v2_sessions WHERE expires_at <= ?", (now,))

    def get(self, session_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as connection, connection:
            self._purge_expired(connection)
            row = connection.execute(
                "SELECT payload_json FROM v2_sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, session_id: str, session: dict[str, Any]) -> None:
        expires_at = (datetime.now(timezone.utc) + timedelta(hours=SESSION_TTL_HOURS)).isoformat()
        payload = json.dumps(session, separators=(",", ":"))
        with closing(self._connect()) as connection, connection:
            self._purge_expired(connection)
            connection.execute(
                """
                INSERT INTO v2_sessions (session_id, payload_json, expires_at)
                VALUES (?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    expires_at = excluded.expires_at
                """,
                (session_id, payload, expires_at),
            )

    def delete(self, session_id: str) -> bool:
        """Delete one session and report whether it existed."""
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute(
                "DELETE FROM v2_sessions WHERE session_id = ?",
                (session_id,),
            )
        return cursor.rowcount > 0

    def clear(self) -> None:
        """Remove local sessions; intended for tests and local reset only."""
        with closing(self._connect()) as connection, connection:
            connection.execute("DELETE FROM v2_sessions")
