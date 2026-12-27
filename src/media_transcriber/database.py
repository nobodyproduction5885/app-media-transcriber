from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def new_id() -> str:
    return str(uuid.uuid4())


SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;
PRAGMA busy_timeout=5000;

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    stored_path TEXT,
    original_name TEXT,
    mime_type TEXT,
    duration_ms INTEGER,
    sample_rate INTEGER,
    channels INTEGER,
    codec TEXT,
    process_id INTEGER,
    device_id TEXT,
    playback_rate REAL NOT NULL DEFAULT 1.0,
    status TEXT NOT NULL DEFAULT 'ready',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sources_session ON sources(session_id, created_at);

CREATE TABLE IF NOT EXISTS clock_map_segments (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    capture_start_ms REAL NOT NULL,
    capture_end_ms REAL,
    source_start_ms REAL NOT NULL,
    playback_rate REAL NOT NULL,
    rate_source TEXT NOT NULL DEFAULT 'user',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_clock_source ON clock_map_segments(source_id, capture_start_ms);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    source_id TEXT REFERENCES sources(id) ON DELETE CASCADE,
    job_type TEXT NOT NULL,
    engine TEXT,
    status TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0,
    message TEXT NOT NULL DEFAULT '',
    options_json TEXT NOT NULL DEFAULT '{}',
    result_json TEXT NOT NULL DEFAULT '{}',
    error TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_session ON jobs(session_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_jobs_source_status ON jobs(source_id, status, created_at DESC);

CREATE TABLE IF NOT EXISTS transcript_segments (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    capture_start_ms REAL NOT NULL,
    capture_end_ms REAL NOT NULL,
    source_start_ms REAL NOT NULL,
    source_end_ms REAL NOT NULL,
    text TEXT NOT NULL,
    speaker TEXT,
    language TEXT,
    confidence REAL,
    words_json TEXT NOT NULL DEFAULT '[]',
    model_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(source_id, ordinal)
);
CREATE INDEX IF NOT EXISTS idx_segments_session_time
    ON transcript_segments(session_id, source_start_ms, ordinal);
CREATE INDEX IF NOT EXISTS idx_segments_source
    ON transcript_segments(source_id, ordinal);

CREATE VIRTUAL TABLE IF NOT EXISTS transcript_fts USING fts5(
    segment_id UNINDEXED,
    session_id UNINDEXED,
    text
);

CREATE TRIGGER IF NOT EXISTS transcript_segments_ai AFTER INSERT ON transcript_segments BEGIN
  INSERT INTO transcript_fts(rowid, segment_id, session_id, text)
  VALUES (new.rowid, new.id, new.session_id, new.text);
END;

CREATE TRIGGER IF NOT EXISTS transcript_segments_ad AFTER DELETE ON transcript_segments BEGIN
  DELETE FROM transcript_fts WHERE rowid = old.rowid;
END;

CREATE TRIGGER IF NOT EXISTS transcript_segments_au AFTER UPDATE OF text ON transcript_segments BEGIN
  DELETE FROM transcript_fts WHERE rowid = old.rowid;
  INSERT INTO transcript_fts(rowid, segment_id, session_id, text)
  VALUES (new.rowid, new.id, new.session_id, new.text);
END;
"""


class Database:
    """Thread-local SQLite access with an application-wide close registry.

    SQLite's connection context manager commits or rolls back; it does not close
    the connection. The registry therefore owns every connection explicitly so
    request threads and worker threads can be closed deterministically during
    application shutdown.
    """

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._write_lock = threading.RLock()
        self._connections_lock = threading.RLock()
        self._connections: dict[int, sqlite3.Connection] = {}
        self._closed = False
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        with self._connections_lock:
            if self._closed:
                raise RuntimeError("Database has been closed")
        connection = sqlite3.connect(
            self.path,
            timeout=10,
            isolation_level=None,
            check_same_thread=False,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=5000")
        with self._connections_lock:
            if self._closed:
                connection.close()
                raise RuntimeError("Database has been closed")
            self._connections[id(connection)] = connection
        return connection

    @property
    def connection(self) -> sqlite3.Connection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = self._connect()
            self._local.connection = connection
        return connection

    @property
    def open_connection_count(self) -> int:
        with self._connections_lock:
            return len(self._connections)

    def initialize(self) -> None:
        connection = self._connect()
        try:
            connection.executescript(SCHEMA)
        finally:
            self._close_connection(connection)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._write_lock:
            connection = self.connection
            if connection.in_transaction:
                savepoint = "nested_" + uuid.uuid4().hex
                connection.execute(f"SAVEPOINT {savepoint}")
                try:
                    yield connection
                except Exception:
                    connection.execute(f"ROLLBACK TO {savepoint}")
                    raise
                finally:
                    connection.execute(f"RELEASE {savepoint}")
                return
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except Exception:
                connection.execute("ROLLBACK")
                raise
            else:
                connection.execute("COMMIT")

    @contextmanager
    def snapshot(self) -> Iterator[sqlite3.Connection]:
        """One WAL read snapshot, including nested repository/store reads."""
        connection = self.connection
        if connection.in_transaction:
            yield connection
            return
        connection.execute("BEGIN")
        try:
            yield connection
        finally:
            connection.execute("ROLLBACK")

    def execute(
        self,
        sql: str,
        parameters: Sequence[Any] | Mapping[str, Any] = (),
    ) -> sqlite3.Cursor:
        with self._write_lock:
            return self.connection.execute(sql, parameters)

    def query_one(
        self,
        sql: str,
        parameters: Sequence[Any] | Mapping[str, Any] = (),
    ) -> dict[str, Any] | None:
        row = self.connection.execute(sql, parameters).fetchone()
        return self.deserialize_row(row) if row else None

    def query_all(
        self,
        sql: str,
        parameters: Sequence[Any] | Mapping[str, Any] = (),
    ) -> list[dict[str, Any]]:
        rows = self.connection.execute(sql, parameters).fetchall()
        return [self.deserialize_row(row) for row in rows]

    @staticmethod
    def deserialize_row(row: sqlite3.Row | Mapping[str, Any]) -> dict[str, Any]:
        result = dict(row)
        for key in (
            "metadata_json",
            "options_json",
            "result_json",
            "words_json",
            "provenance_json",
        ):
            if key in result:
                raw = result.pop(key)
                target = key.removesuffix("_json")
                try:
                    result[target] = json.loads(
                        raw or ("[]" if key == "words_json" else "{}")
                    )
                except (json.JSONDecodeError, TypeError):
                    result[target] = [] if key == "words_json" else {}
        return result

    def close_thread_connection(self) -> None:
        connection = getattr(self._local, "connection", None)
        if connection is not None:
            self._local.connection = None
            self._close_connection(connection)

    def close_all_connections(self) -> None:
        """Close every registered connection after workers have stopped."""
        with self._connections_lock:
            self._closed = True
            connections = list(self._connections.values())
            self._connections.clear()
        self._local.connection = None
        for connection in connections:
            try:
                connection.close()
            except sqlite3.Error:
                pass

    def _close_connection(self, connection: sqlite3.Connection) -> None:
        with self._connections_lock:
            self._connections.pop(id(connection), None)
        try:
            connection.close()
        except sqlite3.Error:
            pass

    def __enter__(self) -> Database:
        return self

    def __exit__(self, *_: object) -> None:
        self.close_all_connections()
