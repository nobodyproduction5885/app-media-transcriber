from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .database import utc_now
from .longform_base import LongFormConflictError, LongFormNotFoundError, require_authoritative

_TERMINAL_CHUNK_STATUSES = ("completed", "failed", "cancelled")


class LongFormChunkMixin:
    """Atomic chunk claims and explicit terminal-state transitions."""

    def list_chunks(self, lineage_id: str) -> list[dict[str, Any]]:
        if not self.db.query_one(
            "SELECT id FROM transcription_lineages WHERE id = ?", (lineage_id,)
        ):
            raise LongFormNotFoundError(f"Lineage {lineage_id} was not found")
        return self.db.query_all(
            """
            SELECT * FROM transcription_chunks
            WHERE lineage_id = ? ORDER BY chunk_index
            """,
            (lineage_id,),
        )

    def claim_next_chunk(self, lineage_id: str) -> dict[str, Any] | None:
        now = utc_now()
        with self.db.transaction() as connection:
            require_authoritative(connection, self._require_lineage(connection, lineage_id))
            chunk = connection.execute(
                """
                SELECT * FROM transcription_chunks
                WHERE lineage_id = ? AND status = 'pending'
                ORDER BY chunk_index LIMIT 1
                """,
                (lineage_id,),
            ).fetchone()
            if not chunk:
                self._refresh_lineage_status(connection, lineage_id)
                return None
            cursor = connection.execute(
                """
                UPDATE transcription_chunks
                SET status = 'running', attempts = attempts + 1,
                    error = NULL, started_at = ?, finished_at = NULL,
                    updated_at = ?
                WHERE id = ? AND status = 'pending'
                """,
                (now, now, chunk["id"]),
            )
            if cursor.rowcount != 1:
                raise LongFormConflictError("Chunk claim lost a concurrent race")
            connection.execute(
                """
                UPDATE transcription_lineages
                SET status = 'running', updated_at = ? WHERE id = ?
                """,
                (now, lineage_id),
            )
            claimed = connection.execute(
                "SELECT * FROM transcription_chunks WHERE id = ?", (chunk["id"],)
            ).fetchone()
            assert claimed is not None
            return self._deserialize_row(claimed)

    def complete_chunk(
        self,
        chunk_id: str,
        *,
        result: Mapping[str, Any],
        cache_path: Path | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.db.transaction() as connection:
            chunk = self._require_chunk(connection, chunk_id)
            if chunk["status"] == "completed":
                return self._lineage_summary(connection, str(chunk["lineage_id"]))
            if chunk["status"] != "running":
                raise LongFormConflictError(
                    f"Chunk {chunk_id} cannot complete from {chunk['status']}"
                )
            connection.execute(
                """
                UPDATE transcription_chunks
                SET status = 'completed', result_json = ?, cache_path = ?,
                    error = NULL, finished_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    json.dumps(dict(result), ensure_ascii=False, separators=(",", ":")),
                    str(cache_path) if cache_path else chunk["cache_path"],
                    now,
                    now,
                    chunk_id,
                ),
            )
            lineage_id = str(chunk["lineage_id"])
            self._refresh_lineage_status(connection, lineage_id)
            return self._lineage_summary(connection, lineage_id)

    def fail_chunk(
        self,
        chunk_id: str,
        *,
        error: str,
        retryable: bool = True,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.db.transaction() as connection:
            chunk = self._require_chunk(connection, chunk_id)
            if chunk["status"] != "running":
                raise LongFormConflictError(
                    f"Chunk {chunk_id} cannot fail from {chunk['status']}"
                )
            failures = int(chunk["failure_attempts"] or 0) + 1
            next_status = (
                "pending"
                if retryable and failures < int(chunk["max_attempts"])
                else "failed"
            )
            connection.execute(
                """
                UPDATE transcription_chunks
                SET status = ?, failure_attempts = ?, error = ?,
                    finished_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (next_status, failures, str(error)[:4000], now, now, chunk_id),
            )
            lineage_id = str(chunk["lineage_id"])
            self._refresh_lineage_status(connection, lineage_id)
            return self._lineage_summary(connection, lineage_id)

    def cancel_chunk(
        self,
        chunk_id: str,
        *,
        reason: str = "Cancelled",
    ) -> dict[str, Any]:
        now = utc_now()
        with self.db.transaction() as connection:
            chunk = self._require_chunk(connection, chunk_id)
            lineage_id = str(chunk["lineage_id"])
            if chunk["status"] in _TERMINAL_CHUNK_STATUSES:
                return self._lineage_summary(connection, lineage_id)
            connection.execute(
                """
                UPDATE transcription_chunks
                SET status = 'cancelled', error = ?, finished_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (str(reason)[:4000], now, now, chunk_id),
            )
            self._refresh_lineage_status(connection, lineage_id)
            return self._lineage_summary(connection, lineage_id)

    def retry_failed(
        self,
        lineage_id: str,
        *,
        include_cancelled: bool = True,
        max_attempts: int | None = None,
    ) -> dict[str, Any]:
        now = utc_now()
        with self.db.transaction() as connection:
            require_authoritative(connection, self._require_lineage(connection, lineage_id))
            statuses = ["failed"]
            if include_cancelled:
                statuses.append("cancelled")
            placeholders = ",".join("?" for _ in statuses)
            parameters: list[Any] = [now]
            if max_attempts is None:
                max_sql = ", max_attempts = MAX(max_attempts, failure_attempts + 1)"
            else:
                bounded = max(1, min(int(max_attempts), 20))
                max_sql = ", max_attempts = MAX(max_attempts, failure_attempts + 1, ?)"
                parameters.append(bounded)
            parameters.extend([lineage_id, *statuses])
            connection.execute(
                f"""
                UPDATE transcription_chunks
                SET status = 'pending', error = NULL, finished_at = NULL,
                    updated_at = ?{max_sql}
                WHERE lineage_id = ? AND status IN ({placeholders})
                """,
                parameters,
            )
            self._refresh_lineage_status(connection, lineage_id)
            return self._lineage_summary(connection, lineage_id)
