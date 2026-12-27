from __future__ import annotations

from pathlib import Path
from typing import Any

from .chunking import reconcile_completed_chunks
from .database import utc_now
from .longform_base import LongFormConflictError


class LongFormRecoveryMixin:
    """Restart recovery, cache ownership, and progressive reconciliation."""

    def recover_interrupted(self) -> dict[str, int]:
        """Recover abandoned running chunks without discarding accepted work."""

        now = utc_now()
        with self.db.transaction() as connection:
            running = connection.execute(
                "SELECT id, lineage_id, attempts, failure_attempts, max_attempts "
                "FROM transcription_chunks WHERE status = 'running'"
            ).fetchall()
            recovered = 0
            exhausted = 0
            lineage_ids: set[str] = set()
            for chunk in running:
                lineage_ids.add(str(chunk["lineage_id"]))
                failure_attempts = int(chunk["failure_attempts"] or 0) + 1
                next_status = (
                    "pending"
                    if failure_attempts < int(chunk["max_attempts"])
                    else "failed"
                )
                if next_status == "pending":
                    recovered += 1
                else:
                    exhausted += 1
                connection.execute(
                    """
                    UPDATE transcription_chunks
                    SET status = ?, failure_attempts = ?, error = ?,
                        finished_at = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        next_status,
                        failure_attempts,
                        "Interrupted by application restart",
                        now,
                        now,
                        chunk["id"],
                    ),
                )
            for lineage_id in lineage_ids:
                self._refresh_lineage_status(connection, lineage_id)
            return {"recovered": recovered, "exhausted": exhausted}

    def set_chunk_cache_path(self, chunk_id: str, path: Path | None) -> dict[str, Any]:
        with self.db.transaction() as connection:
            chunk = self._require_chunk(connection, chunk_id)
            connection.execute(
                "UPDATE transcription_chunks SET cache_path = ?, updated_at = ? WHERE id = ?",
                (str(path) if path else None, utc_now(), chunk_id),
            )
            updated = connection.execute(
                "SELECT * FROM transcription_chunks WHERE id = ?", (chunk_id,)
            ).fetchone()
            assert updated is not None
            return self._deserialize_row(updated)

    def cleanup_cache(self, lineage_id: str, *, cache_root: Path) -> dict[str, Any]:
        """Hold the same write transaction used by job creation until deletion ends.

        A failed/rejected path stays attached, with a durable privacy-safe code.
        Missing files are retryable successes after an interrupted cleanup.
        """
        from .services.longform_media import remove_cache_files

        result = {"lineage_id": lineage_id, "removed": 0, "missing": 0,
                  "rejected": 0, "failed": 0}
        with self.db.transaction() as connection:
            lineage = self._require_lineage(connection, lineage_id)
            active = connection.execute(
                "SELECT id FROM jobs WHERE source_id = ? AND status IN ('queued', 'running') LIMIT 1",
                (lineage["source_id"],),
            ).fetchone()
            if active:
                raise LongFormConflictError("Source has active work; finish it before cache cleanup")
            media_paths = {Path(row["stored_path"]).resolve() for row in connection.execute(
                "SELECT stored_path FROM sources WHERE stored_path IS NOT NULL"
            )}
            rows = connection.execute(
                "SELECT id, cache_path FROM transcription_chunks WHERE lineage_id = ? AND cache_path IS NOT NULL",
                (lineage_id,),
            ).fetchall()
            for row in rows:
                code = None
                try:
                    path = Path(row["cache_path"])
                    if path.resolve() in media_paths:
                        counts = {"rejected": 1}
                    else:
                        counts = remove_cache_files([path], cache_root=cache_root)
                    for key, value in counts.items():
                        result[key] += value
                    if counts.get("rejected"):
                        code = "cache_path_rejected"
                except OSError:
                    result["failed"] += 1
                    code = "cache_deletion_failed"
                if code:
                    connection.execute(
                        "UPDATE transcription_chunks SET cleanup_error = ?, updated_at = ? WHERE id = ?",
                        (code, utc_now(), row["id"]),
                    )
                else:
                    connection.execute(
                        "UPDATE transcription_chunks SET cache_path = NULL, cleanup_error = NULL, updated_at = ? WHERE id = ?",
                        (utc_now(), row["id"]),
                    )
        return result

    def clear_cache_paths(self, lineage_id: str) -> list[Path]:
        """Unsafe detach-before-delete is no longer supported."""
        raise LongFormConflictError("Use coordinated cleanup_cache; cache paths must remain durable until deletion")

    def completed_chunks(self, lineage_id: str) -> list[dict[str, Any]]:
        return self.db.query_all(
            """
            SELECT * FROM transcription_chunks
            WHERE lineage_id = ? AND status = 'completed'
            ORDER BY chunk_index
            """,
            (lineage_id,),
        )

    def reconcile(self, lineage_id: str) -> list[dict[str, Any]]:
        # Pass the complete manifest, not only completed rows. Pending later
        # chunks still own their left boundary during progressive assembly.
        return reconcile_completed_chunks(self.list_chunks(lineage_id))

