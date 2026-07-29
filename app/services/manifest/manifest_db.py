"""
Persistent manifest of ingested files and watched directories.

Uses SQLite because this is a single-machine tool watching local folders --
no need for a client-server DB. This is what makes daily re-scans cheap:
instead of re-ingesting everything, the scanner diffs the directory listing
against this manifest by (path, mtime) and only touches new or changed files.

Survives restarts, unlike the old in-memory _STATUS dict, and is readable
from both the FastAPI process and Celery worker processes since they all
point at the same file.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import get_settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ingested_files (
    path TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    file_mtime REAL NOT NULL,
    file_hash TEXT,
    status TEXT NOT NULL,
    last_ingested_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_ingested_files_video_id ON ingested_files(video_id);

CREATE TABLE IF NOT EXISTS watched_directories (
    path TEXT PRIMARY KEY,
    added_at TEXT NOT NULL
);
"""


@contextmanager
def _connect():
    settings = get_settings()
    db_path = Path(settings.manifest_db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with _connect() as conn:
        conn.executescript(_SCHEMA)
        # Migration for DBs created before file_hash was added.
        try:
            conn.execute("ALTER TABLE ingested_files ADD COLUMN file_hash TEXT")
        except sqlite3.OperationalError:
            pass  # column already exists


def get_file_record(path: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM ingested_files WHERE path = ?", (path,)
        ).fetchone()
        return dict(row) if row else None


def upsert_file(path: str, video_id: str, file_mtime: float, status: str, file_hash: str | None = None) -> None:
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO ingested_files (path, video_id, file_mtime, file_hash, status, last_ingested_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                video_id=excluded.video_id,
                file_mtime=excluded.file_mtime,
                file_hash=COALESCE(excluded.file_hash, ingested_files.file_hash),
                status=excluded.status,
                last_ingested_at=excluded.last_ingested_at
            """,
            (path, video_id, file_mtime, file_hash, status, datetime.now(timezone.utc).isoformat()),
        )


def update_status_by_video_id(video_id: str, status: str) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE ingested_files SET status = ?, last_ingested_at = ? WHERE video_id = ?",
            (status, datetime.now(timezone.utc).isoformat(), video_id),
        )


def get_status_by_video_id(video_id: str) -> str | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT status FROM ingested_files WHERE video_id = ?", (video_id,)
        ).fetchone()
        return row["status"] if row else None


def list_all_files() -> list[dict]:
    with _connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM ingested_files ORDER BY last_ingested_at DESC")]


def add_watched_dir(path: str) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO watched_directories (path, added_at) VALUES (?, ?)",
            (path, datetime.now(timezone.utc).isoformat()),
        )


def remove_watched_dir(path: str) -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM watched_directories WHERE path = ?", (path,))


def list_watched_dirs() -> list[str]:
    with _connect() as conn:
        return [r["path"] for r in conn.execute("SELECT path FROM watched_directories")]
