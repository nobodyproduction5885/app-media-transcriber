from __future__ import annotations

import json
from typing import Any, Mapping

from .chunking import (
    canonical_transcription_options,
    pipeline_fingerprint,
    plan_chunks,
)
from .database import new_id, utc_now
from .longform_base import (
    LineageSelection,
    LongFormConflictError,
    LongFormNotFoundError,
    LINEAGE_ORDER,
    authoritative_lineage,
)
from .services.durations import resolve_source_durations


class LongFormLineageMixin:
    """Create, resume, attach, and inspect durable transcription lineages."""

    def create_or_resume_lineage(
        self,
        *,
        source_id: str,
        source_fingerprint: str,
        duration_ms: int,
        options: Mapping[str, Any],
        resume: bool = True,
        force_new: bool = False,
    ) -> LineageSelection:
        duration_ms = int(duration_ms)
        if duration_ms <= 0:
            raise ValueError("Long-form transcription requires a positive duration")
        source_fingerprint = str(source_fingerprint).strip()
        if not source_fingerprint:
            raise ValueError("source_fingerprint cannot be blank")

        canonical = canonical_transcription_options(options)
        chunk_duration_ms = int(canonical["chunk_duration_seconds"]) * 1000
        overlap_ms = int(canonical["chunk_overlap_seconds"]) * 1000
        max_attempts = max(1, min(int(canonical["max_chunk_attempts"]), 20))
        plans = plan_chunks(
            duration_ms,
            chunk_duration_ms=chunk_duration_ms,
            overlap_ms=overlap_ms,
        )
        compatibility = pipeline_fingerprint(source_fingerprint, canonical)

        with self.db.transaction() as connection:
            source = connection.execute(
                "SELECT id, session_id FROM sources WHERE id = ?", (source_id,)
            ).fetchone()
            if not source:
                raise LongFormNotFoundError(f"Source {source_id} was not found")

            if resume and not force_new:
                existing = authoritative_lineage(connection, source_id)
                if existing and existing["pipeline_fingerprint"] == compatibility:
                    lineage_id = str(existing["id"])
                    now = utc_now()
                    # Operator cancellation is not a recognition failure. A compatible
                    # resume requeues only cancelled work and preserves all accepted chunks.
                    connection.execute(
                        """
                        UPDATE transcription_chunks
                        SET status = CASE WHEN status = 'cancelled' THEN 'pending' ELSE status END,
                            error = CASE WHEN status = 'cancelled' THEN NULL ELSE error END,
                            finished_at = CASE WHEN status = 'cancelled' THEN NULL ELSE finished_at END,
                            max_attempts = CASE
                                WHEN status = 'completed' THEN max_attempts
                                ELSE MAX(max_attempts, ?)
                            END,
                            updated_at = ?
                        WHERE lineage_id = ?
                        """,
                        (max_attempts, now, lineage_id),
                    )
                    self._refresh_lineage_status(connection, lineage_id)
                    return LineageSelection(
                        lineage=self._lineage_summary(connection, lineage_id),
                        reused=True,
                        created_chunk_count=0,
                    )

            lineage_id = new_id()
            now = utc_now()
            # Compatibility and instance identity are separate. This allows an
            # explicit fresh run with identical options without violating a unique key.
            instance_key = f"{compatibility}:{lineage_id}"
            connection.execute(
                """
                INSERT INTO transcription_lineages(
                    id, session_id, source_id, source_fingerprint,
                    pipeline_fingerprint, instance_key, engine, model,
                    options_json, source_duration_ms, chunk_duration_ms,
                    overlap_ms, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                """,
                (
                    lineage_id,
                    source["session_id"],
                    source_id,
                    source_fingerprint,
                    compatibility,
                    instance_key,
                    canonical["engine"],
                    canonical["model"],
                    json.dumps(canonical, ensure_ascii=False, sort_keys=True),
                    duration_ms,
                    chunk_duration_ms,
                    overlap_ms,
                    now,
                    now,
                ),
            )
            connection.executemany(
                """
                INSERT INTO transcription_chunks(
                    id, lineage_id, chunk_index, core_start_ms, core_end_ms,
                    decode_start_ms, decode_end_ms, status, attempts,
                    failure_attempts, max_attempts, result_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', 0, 0, ?, '{}', ?, ?)
                """,
                [
                    (
                        new_id(),
                        lineage_id,
                        plan.index,
                        plan.core_start_ms,
                        plan.core_end_ms,
                        plan.decode_start_ms,
                        plan.decode_end_ms,
                        max_attempts,
                        now,
                        now,
                    )
                    for plan in plans
                ],
            )
            return LineageSelection(
                lineage=self._lineage_summary(connection, lineage_id),
                reused=False,
                created_chunk_count=len(plans),
            )

    def attach_job(self, job_id: str, lineage_id: str) -> None:
        with self.db.transaction() as connection:
            lineage = self._require_lineage(connection, lineage_id)
            job = connection.execute(
                "SELECT id, session_id, source_id, lineage_id FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if not job:
                raise LongFormNotFoundError(f"Job {job_id} was not found")
            if job["session_id"] != lineage["session_id"] or job["source_id"] != lineage["source_id"]:
                raise LongFormConflictError("Job and lineage do not belong to the same source")
            existing = job["lineage_id"]
            if existing == lineage_id:
                return
            if existing:
                raise LongFormConflictError(
                    f"Job {job_id} is already attached to lineage {existing}"
                )
            connection.execute(
                "UPDATE jobs SET lineage_id = ? WHERE id = ? AND lineage_id IS NULL",
                (lineage_id, job_id),
            )

    def list_lineages(self, source_id: str) -> list[dict[str, Any]]:
        with self.db.snapshot() as connection:
            if not connection.execute("SELECT id FROM sources WHERE id = ?", (source_id,)).fetchone():
                raise LongFormNotFoundError(f"Source {source_id} was not found")
            rows = connection.execute(
                f"SELECT id FROM transcription_lineages WHERE source_id = ? ORDER BY {LINEAGE_ORDER}",
                (source_id,),
            ).fetchall()
            return [self._lineage_summary(connection, str(row["id"])) for row in rows]

    def get_lineage(self, lineage_id: str) -> dict[str, Any]:
        with self.db.snapshot() as connection:
            return self._lineage_summary(connection, lineage_id)

    def session_completeness(
        self, session_id: str, *, source_id: str | None = None
    ) -> dict[str, Any]:
        """Coverage means published coverage of the authoritative lineage."""
        with self.db.snapshot() as connection:
            clauses = ["session_id = ?"]
            parameters: list[Any] = [session_id]
            if source_id:
                clauses.append("id = ?")
                parameters.append(source_id)
            sources = self.db.query_all(
                f"SELECT * FROM sources WHERE {' AND '.join(clauses)} ORDER BY created_at, rowid",
                parameters,
            )
            if source_id and not sources:
                raise LongFormNotFoundError(f"Source {source_id} was not found")
            summaries = []
            for source in sources:
                latest = authoritative_lineage(connection, str(source["id"]))
                lineage = self._lineage_summary(connection, latest["id"]) if latest else None
                try:
                    durations = resolve_source_durations(source)
                    duration = durations.source_duration_ms
                except (ValueError, TypeError, OverflowError):
                    duration = None
                if lineage:
                    duration = lineage["source_duration_ms"]
                published_ms = lineage["published_source_ms"] if lineage else 0
                complete = bool(lineage and lineage["publication_complete"]
                                and lineage["publication_status"] == "published")
                item = {
                    "source_id": source["id"], "source_name": source["name"],
                    "capture_duration_ms": source.get("duration_ms") or None,
                    "source_duration_ms": duration, "duration_known": duration is not None,
                    "lineage_id": lineage["id"] if lineage else None,
                    "published_lineage_id": lineage["published_lineage_id"] if lineage else None,
                    "model_id": lineage["model"] if lineage else None,
                    "status": lineage["status"] if lineage else "untranscribed",
                    "publication_status": lineage["publication_status"] if lineage else "untracked",
                    "recognition_complete": bool(lineage and lineage["is_complete"]),
                    "recognition_coverage": lineage["coverage"] if lineage else (0.0 if duration else None),
                    "recognized_source_ms": lineage["completed_ms"] if lineage else 0,
                    "completed_source_ms": published_ms,
                    "coverage": published_ms / duration if duration else None,
                    "is_complete": complete, "is_partial": bool(published_ms) and not complete,
                }
                for key in ("total", "completed", "pending", "running", "failed", "cancelled"):
                    item[key + "_chunks"] = lineage[key + "_chunks"] if lineage else 0
                summaries.append(item)
            known = bool(summaries) and all(s["duration_known"] for s in summaries)
            total = sum(s["source_duration_ms"] or 0 for s in summaries)
            published = sum(s["completed_source_ms"] for s in summaries)
            complete = bool(summaries) and all(s["is_complete"] for s in summaries)
            return {"sources": summaries, "duration_known": known,
                    "total_source_ms": total if known else None,
                    "known_source_ms": total, "completed_source_ms": published,
                    "coverage": published / total if known and total else None,
                    "is_complete": complete, "is_partial": bool(published) and not complete}
