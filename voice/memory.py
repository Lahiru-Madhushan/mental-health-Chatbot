"""Opt-in long-term memory: one short summary per user in a local SQLite file. No raw transcripts stored."""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

from . import config as cfg


class MemoryStore:
    def __init__(self, path: Path | None = None):
        self.path = Path(path or cfg.MEMORY_DB)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._conn() as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS summaries (user_id TEXT PRIMARY KEY, summary TEXT NOT NULL, updated REAL NOT NULL)"
            )

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def get(self, user_id: str) -> str:
        with self._lock, self._conn() as c:
            row = c.execute("SELECT summary FROM summaries WHERE user_id=?", (user_id,)).fetchone()
        return row[0] if row else ""

    def save(self, user_id: str, summary: str) -> None:
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO summaries(user_id, summary, updated) VALUES(?,?,?) "
                "ON CONFLICT(user_id) DO UPDATE SET summary=excluded.summary, updated=excluded.updated",
                (user_id, summary, time.time()),
            )

    def delete(self, user_id: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM summaries WHERE user_id=?", (user_id,))
