from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from .database import Database, utc_now
from .longform_schema import SCHEMA


class LongFormError(RuntimeError):
    """Base error for durable long-form state operations."""


class LongFormNotFoundError(LongFormError, LookupError):
    pass


class LongFormConflictError(LongFormError):
    pass


LINEAGE_ORDER = "created_at DESC, rowid DESC"


def authoritative_lineage(connection: sqlite3.Connection, source_id: str) -> Any:
    return connection.execute(
        f"SELECT * FROM transcription_lineages WHERE source_id = ? ORDER BY {LINEAGE_ORDER} LIMIT 1",
        (source_id,),
    ).fetchone()


def require_authoritative(connection: sqlite3.Connection, lineage: Any) -> None:
    newest = authoritative_lineage(connection, lineage["source_id"])
    if newest and newest["id"] != lineage["id"]:
        raise LongFormConflictError(
            "A newer lineage is authoritative; older lineages are read-only. Start a fresh run to change profiles."
        )


@dataclass(frozen=True, slots=True)
class LineageSelection:
    lineage: dict[str, Any]
    reused: bool
    created_chunk_count: int


class LongFormStoreBase:
    """Shared schema, lookup, deserialization, and summary behavior."""

    def __init__(self, database: Database):
        self.db = database
        self.initialize()

    def initialize(self) -> None:
        # sqlite3.executescript manages its own transaction boundary, so run the
        # idempotent CREATE statements before entering Database.transaction().
        self.db.connection.executescript(SCHEMA)
        with self.db.transaction() as connection:
            self._ensure_column(
                connection,
                "transcription_chunks",
                "failure_attempts",
                "INTEGER NOT NULL DEFAULT 0",
            )
            self._ensure_column(connection, "jobs", "lineage_id", "TEXT")
            self._ensure_column(connection, "transcription_chunks", "cleanup_error", "TEXT")
            self._ensure_column(connection, "transcript_segments", "lineage_id", "TEXT")
            self._ensure_column(connection, "transcript_segments", "chunk_id", "TEXT")
            self._ensure_column(
                connection,
                "transcript_segments",
                "is_partial",
                "INTEGER NOT NULL DEFAULT 0",
            )
            self._ensure_column(
                connection,
                "transcript_segments",
                "provenance_json",
                "TEXT NOT NULL DEFAULT '{}'",
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_lineage "
                "ON jobs(lineage_id, created_at DESC)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_segments_lineage "
                "ON transcript_segments(lineage_id, ordinal)"
            )

    @staticmethod
    def _ensure_column(
        connection: sqlite3.Connection,
        table: str,
        column: str,
        declaration: str,
    ) -> None:
        existing = {
            str(row["name"])
            for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in existing:
            connection.execute(
                f"ALTER TABLE {table} ADD COLUMN {column} {declaration}"
            )

    def _require_lineage(
        self, connection: sqlite3.Connection, lineage_id: str
    ) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM transcription_lineages WHERE id = ?", (lineage_id,)
        ).fetchone()
        if not row:
            raise LongFormNotFoundError(f"Lineage {lineage_id} was not found")
        return row

    def _require_chunk(
        self, connection: sqlite3.Connection, chunk_id: str
    ) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM transcription_chunks WHERE id = ?", (chunk_id,)
        ).fetchone()
        if not row:
            raise LongFormNotFoundError(f"Chunk {chunk_id} was not found")
        return row

    def _refresh_lineage_status(
        self, connection: sqlite3.Connection, lineage_id: str
    ) -> str:
        counts = connection.execute(
            """
            SELECT COUNT(*) AS total,
                   SUM(status = 'pending') AS pending,
                   SUM(status = 'running') AS running,
                   SUM(status = 'completed') AS completed,
                   SUM(status = 'failed') AS failed,
                   SUM(status = 'cancelled') AS cancelled
            FROM transcription_chunks WHERE lineage_id = ?
            """,
            (lineage_id,),
        ).fetchone()
        if not counts or int(counts["total"] or 0) == 0:
            status = "failed"
        elif int(counts["completed"] or 0) == int(counts["total"]):
            status = "completed"
        elif int(counts["running"] or 0) > 0:
            status = "running"
        elif int(counts["completed"] or 0) > 0:
            status = "partial"
        elif int(counts["failed"] or 0) > 0 and int(counts["pending"] or 0) == 0:
            status = "failed"
        elif int(counts["cancelled"] or 0) > 0 and int(counts["pending"] or 0) == 0:
            status = "cancelled"
        else:
            status = "pending"
        connection.execute(
            "UPDATE transcription_lineages SET status = ?, updated_at = ? WHERE id = ?",
            (status, utc_now(), lineage_id),
        )
        return status

    def _deserialize_row(self, row: sqlite3.Row) -> dict[str, Any]:
        deserialize = getattr(self.db, "deserialize_row", None)
        if callable(deserialize):
            result = deserialize(row)
        else:
            legacy = getattr(self.db, "_deserialize", None)
            result = legacy(dict(row)) if callable(legacy) else dict(row)

        # The foundation Database knows the original JSON columns. Decode any
        # additive long-form JSON columns that remain after that shared helper.
        for key in (
            "metadata_json",
            "options_json",
            "result_json",
            "words_json",
            "provenance_json",
        ):
            if key not in result:
                continue
            raw = result.pop(key)
            target = key.removesuffix("_json")
            try:
                result[target] = json.loads(
                    raw or ("[]" if key == "words_json" else "{}")
                )
            except (json.JSONDecodeError, TypeError):
                result[target] = [] if key == "words_json" else {}
        return result

    def _lineage_summary(
        self, connection: sqlite3.Connection, lineage_id: str
    ) -> dict[str, Any]:
        lineage = self._require_lineage(connection, lineage_id)
        counts = connection.execute(
            """
            SELECT COUNT(*) AS total_chunks,
                   SUM(status = 'pending') AS pending_chunks,
                   SUM(status = 'running') AS running_chunks,
                   SUM(status = 'completed') AS completed_chunks,
                   SUM(status = 'failed') AS failed_chunks,
                   SUM(status = 'cancelled') AS cancelled_chunks,
                   COALESCE(SUM(CASE WHEN status = 'completed'
                       THEN core_end_ms - core_start_ms ELSE 0 END), 0) AS completed_ms,
                   COALESCE(SUM(attempts), 0) AS attempts,
                   COALESCE(SUM(failure_attempts), 0) AS failure_attempts
            FROM transcription_chunks WHERE lineage_id = ?
            """,
            (lineage_id,),
        ).fetchone()
        result = self._deserialize_row(lineage)
        count_values = dict(counts) if counts else {}
        for key in (
            "total_chunks",
            "pending_chunks",
            "running_chunks",
            "completed_chunks",
            "failed_chunks",
            "cancelled_chunks",
            "completed_ms",
            "attempts",
            "failure_attempts",
        ):
            result[key] = int(count_values.get(key) or 0)
        total_ms = int(result["source_duration_ms"])
        completed_ms = min(total_ms, int(result["completed_ms"]))
        result["completed_ms"] = completed_ms
        result["coverage"] = completed_ms / total_ms if total_ms > 0 else 0.0
        result["progress"] = result["coverage"]
        result["is_complete"] = (
            result["total_chunks"] > 0
            and result["completed_chunks"] == result["total_chunks"]
        )
        result["is_partial"] = completed_ms > 0 and not result["is_complete"]
        result["remaining_chunks"] = max(
            0, result["total_chunks"] - result["completed_chunks"]
        )
        newest = authoritative_lineage(connection, str(lineage["source_id"]))
        result["is_authoritative"] = bool(newest and newest["id"] == lineage_id)
        publication = connection.execute(
            "SELECT * FROM transcript_publications WHERE source_id = ?", (lineage["source_id"],)
        ).fetchone()
        recovery = connection.execute(
            "SELECT recovery_status FROM transcription_recovery WHERE lineage_id = ?", (lineage_id,)
        ).fetchone()
        published_here = bool(publication and publication["lineage_id"] == lineage_id)
        result["published_lineage_id"] = publication["lineage_id"] if publication else None
        result["published_source_ms"] = int(publication["completed_source_ms"]) if published_here else 0
        result["publication_complete"] = bool(published_here and publication["is_complete"]
                                               and result["is_complete"])
        result["publication_status"] = (
            "conflict" if recovery and recovery["recovery_status"] == "blocked" else
            "pending" if not published_here else
            "behind" if publication["completed_chunks"] != result["completed_chunks"] else
            "published"
        )
        return result
