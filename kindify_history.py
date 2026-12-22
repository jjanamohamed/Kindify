"""Small local SQLite run history for the Kindify demo."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

BASE = Path(__file__).resolve().parent
DEFAULT_DB = BASE / "data" / "kindify_history.sqlite3"


class HistoryStore:
    """Keep all successful classification runs in one project-relative database."""

    def __init__(self, path: Path | str = DEFAULT_DB):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                input_text TEXT NOT NULL,
                arabic_text TEXT NOT NULL,
                input_language TEXT NOT NULL,
                overall TEXT NOT NULL,
                results_json TEXT NOT NULL
            )""")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def save(self, input_text: str, arabic_text: str, input_language: str | None,
             overall: str, results: dict) -> int:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as db:
            cur = db.execute(
                "INSERT INTO runs(created_at,input_text,arabic_text,input_language,overall,results_json) "
                "VALUES(?,?,?,?,?,?)",
                (now, input_text, arabic_text, input_language or "Arabic", overall,
                 json.dumps(results, ensure_ascii=False, separators=(",", ":"))),
            )
            return int(cur.lastrowid)

    def list_runs(self) -> list[dict]:
        with self._connect() as db:
            rows = db.execute("SELECT * FROM runs ORDER BY id DESC").fetchall()
        return [{**dict(row), "results": json.loads(row["results_json"])} for row in rows]
