from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Sequence

from .database import Database, new_id, utc_now


class NotFoundError(LookupError):
    pass


class ConflictError(RuntimeError):
    pass


_UNSET = object()
_ACTIVE_JOB_STATUSES = ("queued", "running")


def _required_text(value: str, field: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field} cannot be blank")
    return cleaned


class Repository:
    def __init__(self, database: Database):
        self.db = database

    # Sessions -----------------------------------------------------------------
    def create_session(self, title: str) -> dict[str, Any]:
        session_id = new_id()
        now = utc_now()
        cleaned_title = _required_text(title, "Session title")
        with self.db.transaction() as connection:
            connection.execute(
                "INSERT INTO sessions(id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (session_id, cleaned_title, now, now),
            )
        return self.get_session(session_id)

    def ensure_demo_session(self) -> dict[str, Any]:
        existing = self.db.query_one(
            "SELECT * FROM sessions ORDER BY created_at LIMIT 1"
        )
        if existing:
            return existing
        session = self.create_session("Media transcription workspace")
        self.seed_demo(session["id"])
        return self.get_session(session["id"])

    def list_sessions(self) -> list[dict[str, Any]]:
        # Pre-aggregate each child table independently. Joining all three child
        # tables first multiplies rows (sources x segments x jobs) and becomes
        # prohibitively expensive for long-form sessions.
        return self.db.query_all(
            """
            WITH source_counts AS (
                SELECT session_id, COUNT(*) AS source_count
                FROM sources GROUP BY session_id
            ),
            segment_counts AS (
                SELECT session_id, COUNT(*) AS segment_count
                FROM transcript_segments GROUP BY session_id
            ),
            job_activity AS (
                SELECT session_id,
                       MAX(COALESCE(finished_at, started_at, created_at)) AS last_job_activity
                FROM jobs GROUP BY session_id
            )
            SELECT s.*,
                   COALESCE(sc.source_count, 0) AS source_count,
                   COALESCE(tc.segment_count, 0) AS segment_count,
                   CASE
                     WHEN ja.last_job_activity IS NULL THEN s.updated_at
                     WHEN ja.last_job_activity > s.updated_at THEN ja.last_job_activity
                     ELSE s.updated_at
                   END AS last_activity
            FROM sessions s
            LEFT JOIN source_counts sc ON sc.session_id = s.id
            LEFT JOIN segment_counts tc ON tc.session_id = s.id
            LEFT JOIN job_activity ja ON ja.session_id = s.id
            ORDER BY last_activity DESC
            """
        )

    def get_session(self, session_id: str) -> dict[str, Any]:
        session = self.db.query_one(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        )
        if not session:
            raise NotFoundError(f"Session {session_id} was not found")
        session["sources"] = self.list_sources(session_id)
        session["jobs"] = self.list_jobs(session_id=session_id, limit=30)
        segment_count = self.db.query_one(
            "SELECT COUNT(*) AS count FROM transcript_segments WHERE session_id = ?",
            (session_id,),
        )
        session["segment_count"] = int(segment_count["count"] if segment_count else 0)
        return session

    def update_session(self, session_id: str, title: str) -> dict[str, Any]:
        now = utc_now()
        cleaned_title = _required_text(title, "Session title")
        with self.db.transaction() as connection:
            cursor = connection.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
                (cleaned_title, now, session_id),
            )
            if cursor.rowcount == 0:
                raise NotFoundError(f"Session {session_id} was not found")
        return self.get_session(session_id)

    def delete_session(self, session_id: str) -> list[dict[str, Any]]:
        with self.db.transaction() as connection:
            session = connection.execute(
                "SELECT id FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if not session:
                raise NotFoundError(f"Session {session_id} was not found")
            active = connection.execute(
                """
                SELECT id FROM jobs
                WHERE session_id = ? AND status IN ('queued', 'running')
                ORDER BY created_at LIMIT 1
                """,
                (session_id,),
            ).fetchone()
            if active:
                raise ConflictError(
                    f"Session has active job {active['id']}; cancel or finish it before deletion"
                )
            capturing = connection.execute(
                """
                SELECT id FROM sources
                WHERE session_id = ? AND status = 'capturing'
                ORDER BY created_at LIMIT 1
                """,
                (session_id,),
            ).fetchone()
            if capturing:
                raise ConflictError(
                    f"Session has active capture {capturing['id']}; stop it before deletion"
                )
            source_rows = connection.execute(
                "SELECT * FROM sources WHERE session_id = ? ORDER BY created_at",
                (session_id,),
            ).fetchall()
            connection.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        return [self.db.deserialize_row(row) for row in source_rows]

    def recover_orphaned_captures(self) -> int:
        """Mark capture rows left active by an unclean prior process as errors."""
        interrupted = self.db.query_all(
            "SELECT id FROM sources WHERE status = 'capturing'"
        )
        for item in interrupted:
            source = self.get_source(item["id"])
            metadata = {
                **source.get("metadata", {}),
                "interrupted": True,
                "interruption_reason": "Application exited before capture was finalized",
            }
            self.update_source(item["id"], status="error", metadata=metadata)
        return len(interrupted)

    # Sources ------------------------------------------------------------------
    def create_source(
        self,
        *,
        session_id: str,
        kind: str,
        name: str,
        stored_path: Path | None = None,
        original_name: str | None = None,
        mime_type: str | None = None,
        duration_ms: int | None = None,
        sample_rate: int | None = None,
        channels: int | None = None,
        codec: str | None = None,
        process_id: int | None = None,
        device_id: str | None = None,
        playback_rate: float = 1.0,
        status: str = "ready",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        source_id = new_id()
        now = utc_now()
        cleaned_name = _required_text(name, "Source name")
        with self.db.transaction() as connection:
            if not connection.execute(
                "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
            ).fetchone():
                raise NotFoundError(f"Session {session_id} was not found")
            connection.execute(
                """
                INSERT INTO sources(
                    id, session_id, kind, name, stored_path, original_name, mime_type,
                    duration_ms, sample_rate, channels, codec, process_id, device_id,
                    playback_rate, status, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_id,
                    session_id,
                    kind,
                    cleaned_name,
                    str(stored_path) if stored_path else None,
                    original_name,
                    mime_type,
                    duration_ms,
                    sample_rate,
                    channels,
                    codec,
                    process_id,
                    device_id,
                    playback_rate,
                    status,
                    json.dumps(metadata or {}, separators=(",", ":")),
                    now,
                    now,
                ),
            )
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id)
            )
            connection.execute(
                """
                INSERT INTO clock_map_segments(
                    id, source_id, capture_start_ms, capture_end_ms, source_start_ms,
                    playback_rate, rate_source, created_at
                ) VALUES (?, ?, 0, NULL, 0, ?, 'user', ?)
                """,
                (new_id(), source_id, playback_rate, now),
            )
        return self.get_source(source_id)

    def get_source(self, source_id: str) -> dict[str, Any]:
        source = self.db.query_one(
            """
            SELECT src.*,
                   COUNT(seg.id) AS segment_count,
                   COALESCE(SUM(seg.source_end_ms - seg.source_start_ms), 0) AS transcribed_ms
            FROM sources src
            LEFT JOIN transcript_segments seg ON seg.source_id = src.id
            WHERE src.id = ?
            GROUP BY src.id
            """,
            (source_id,),
        )
        if not source:
            raise NotFoundError(f"Source {source_id} was not found")
        source["clock_map"] = self.db.query_all(
            """
            SELECT * FROM clock_map_segments
            WHERE source_id = ? ORDER BY capture_start_ms
            """,
            (source_id,),
        )
        return source

    def list_sources(self, session_id: str) -> list[dict[str, Any]]:
        return self.db.query_all(
            """
            SELECT src.*,
                   COUNT(seg.id) AS segment_count,
                   COALESCE(SUM(seg.source_end_ms - seg.source_start_ms), 0) AS transcribed_ms
            FROM sources src
            LEFT JOIN transcript_segments seg ON seg.source_id = src.id
            WHERE src.session_id = ?
            GROUP BY src.id
            ORDER BY src.created_at
            """,
            (session_id,),
        )

    def update_source(
        self,
        source_id: str,
        *,
        status: str | None = None,
        metadata: dict[str, Any] | None = None,
        duration_ms: int | None = None,
        sample_rate: int | None = None,
        channels: int | None = None,
        codec: str | None = None,
        stored_path: Path | None = None,
    ) -> dict[str, Any]:
        source = self.get_source(source_id)
        now = utc_now()
        values = {
            "status": status if status is not None else source["status"],
            "metadata_json": json.dumps(
                metadata if metadata is not None else source.get("metadata", {}),
                separators=(",", ":"),
            ),
            "duration_ms": duration_ms if duration_ms is not None else source["duration_ms"],
            "sample_rate": sample_rate if sample_rate is not None else source["sample_rate"],
            "channels": channels if channels is not None else source["channels"],
            "codec": codec if codec is not None else source["codec"],
            "stored_path": str(stored_path) if stored_path is not None else source["stored_path"],
            "updated_at": now,
        }
        with self.db.transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE sources SET status = :status, metadata_json = :metadata_json,
                    duration_ms = :duration_ms, sample_rate = :sample_rate,
                    channels = :channels, codec = :codec, stored_path = :stored_path,
                    updated_at = :updated_at
                WHERE id = :id
                """,
                {**values, "id": source_id},
            )
            if cursor.rowcount == 0:
                raise NotFoundError(f"Source {source_id} was not found")
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, source["session_id"]),
            )
        return self.get_source(source_id)

    def get_source_tree(self, source_id: str) -> list[dict[str, Any]]:
        source = self.get_source(source_id)
        rows = self.list_sources(source["session_id"])
        return self._source_tree_from_rows(rows, source_id)

    @staticmethod
    def _source_tree_from_rows(
        rows: Sequence[dict[str, Any]], source_id: str
    ) -> list[dict[str, Any]]:
        by_id = {item["id"]: item for item in rows}
        if source_id not in by_id:
            raise NotFoundError(f"Source {source_id} was not found")
        selected = {source_id}
        changed = True
        while changed:
            changed = False
            for item in rows:
                parent_id = item.get("metadata", {}).get("parent_source_id")
                if parent_id in selected and item["id"] not in selected:
                    selected.add(item["id"])
                    changed = True
        return [item for item in rows if item["id"] in selected]

    def delete_source_tree(self, source_id: str) -> list[dict[str, Any]]:
        now = utc_now()
        with self.db.transaction() as connection:
            target = connection.execute(
                "SELECT * FROM sources WHERE id = ?", (source_id,)
            ).fetchone()
            if not target:
                raise NotFoundError(f"Source {source_id} was not found")
            session_id = target["session_id"]
            source_rows = [
                self.db.deserialize_row(row)
                for row in connection.execute(
                    "SELECT * FROM sources WHERE session_id = ? ORDER BY created_at",
                    (session_id,),
                ).fetchall()
            ]
            selected = self._source_tree_from_rows(source_rows, source_id)
            ids = [item["id"] for item in selected]
            placeholders = ",".join("?" for _ in ids)
            active = connection.execute(
                f"""
                SELECT id FROM jobs
                WHERE source_id IN ({placeholders})
                  AND status IN ('queued', 'running')
                ORDER BY created_at LIMIT 1
                """,
                ids,
            ).fetchone()
            if active:
                raise ConflictError(
                    f"Source tree has active job {active['id']}; cancel or finish it before deletion"
                )
            capturing = connection.execute(
                f"""
                SELECT id FROM sources
                WHERE id IN ({placeholders}) AND status = 'capturing'
                ORDER BY created_at LIMIT 1
                """,
                ids,
            ).fetchone()
            if capturing:
                raise ConflictError(
                    f"Source tree has active capture {capturing['id']}; stop it before deletion"
                )
            connection.execute(
                f"DELETE FROM sources WHERE id IN ({placeholders})", ids
            )
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id)
            )
        return selected

    def delete_source(self, source_id: str) -> dict[str, Any]:
        deleted = self.delete_source_tree(source_id)
        return next(item for item in deleted if item["id"] == source_id)

    # Jobs ---------------------------------------------------------------------
    def create_job(
        self,
        *,
        session_id: str,
        source_id: str | None,
        job_type: str,
        engine: str | None,
        options: dict[str, Any],
    ) -> dict[str, Any]:
        job_id = new_id()
        now = utc_now()
        with self.db.transaction() as connection:
            if source_id:
                source = connection.execute(
                    "SELECT session_id FROM sources WHERE id = ?", (source_id,)
                ).fetchone()
                if not source:
                    raise NotFoundError(f"Source {source_id} was not found")
                if source["session_id"] != session_id:
                    raise ValueError("Job source does not belong to the selected session")
                active = connection.execute(
                    """
                    SELECT id FROM jobs
                    WHERE source_id = ? AND job_type = ?
                      AND status IN ('queued', 'running')
                    ORDER BY created_at LIMIT 1
                    """,
                    (source_id, job_type),
                ).fetchone()
                if active:
                    raise ConflictError(
                        f"Source already has active {job_type} job {active['id']}"
                    )
            elif not connection.execute(
                "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
            ).fetchone():
                raise NotFoundError(f"Session {session_id} was not found")
            connection.execute(
                """
                INSERT INTO jobs(
                    id, session_id, source_id, job_type, engine, status, progress,
                    message, options_json, result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, 'queued', 0, 'Queued', ?, '{}', ?)
                """,
                (
                    job_id,
                    session_id,
                    source_id,
                    job_type,
                    engine,
                    json.dumps(options, separators=(",", ":")),
                    now,
                ),
            )
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id)
            )
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> dict[str, Any]:
        job = self.db.query_one("SELECT * FROM jobs WHERE id = ?", (job_id,))
        if not job:
            raise NotFoundError(f"Job {job_id} was not found")
        return job

    def list_jobs(
        self,
        *,
        session_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if session_id:
            return self.db.query_all(
                """
                SELECT * FROM jobs WHERE session_id = ?
                ORDER BY created_at DESC LIMIT ?
                """,
                (session_id, limit),
            )
        return self.db.query_all(
            "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)
        )

    def list_active_jobs(
        self,
        *,
        session_id: str | None = None,
        source_ids: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["status IN ('queued', 'running')"]
        parameters: list[Any] = []
        if session_id:
            clauses.append("session_id = ?")
            parameters.append(session_id)
        if source_ids:
            placeholders = ",".join("?" for _ in source_ids)
            clauses.append(f"source_id IN ({placeholders})")
            parameters.extend(source_ids)
        return self.db.query_all(
            f"SELECT * FROM jobs WHERE {' AND '.join(clauses)} ORDER BY created_at",
            parameters,
        )

    def update_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        progress: float | None = None,
        message: str | None = None,
        result: dict[str, Any] | None = None,
        error: str | None | object = _UNSET,
        started: bool = False,
        finished: bool = False,
    ) -> dict[str, Any]:
        job = self.get_job(job_id)
        now = utc_now()
        next_error = job.get("error") if error is _UNSET else error
        with self.db.transaction() as connection:
            cursor = connection.execute(
                """
                UPDATE jobs SET
                    status = ?, progress = ?, message = ?, result_json = ?, error = ?,
                    started_at = ?, finished_at = ?
                WHERE id = ?
                """,
                (
                    status or job["status"],
                    progress if progress is not None else job["progress"],
                    message if message is not None else job["message"],
                    json.dumps(
                        result if result is not None else job.get("result", {}),
                        separators=(",", ":"),
                    ),
                    next_error,
                    now if started and not job.get("started_at") else job.get("started_at"),
                    now if finished else job.get("finished_at"),
                    job_id,
                ),
            )
            if cursor.rowcount == 0:
                raise NotFoundError(f"Job {job_id} was not found")
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, job["session_id"]),
            )
        return self.get_job(job_id)

    # Transcript ---------------------------------------------------------------
    def replace_source_segments(
        self,
        source_id: str,
        segments: Iterable[dict[str, Any]],
        *,
        model_id: str,
    ) -> int:
        source = self.get_source(source_id)
        now = utc_now()
        segment_list = list(segments)
        with self.db.transaction() as connection:
            connection.execute(
                "DELETE FROM transcript_segments WHERE source_id = ?", (source_id,)
            )
            for ordinal, segment in enumerate(segment_list):
                connection.execute(
                    """
                    INSERT INTO transcript_segments(
                        id, session_id, source_id, ordinal,
                        capture_start_ms, capture_end_ms,
                        source_start_ms, source_end_ms,
                        text, speaker, language, confidence, words_json,
                        model_id, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        segment.get("id", new_id()),
                        source["session_id"],
                        source_id,
                        ordinal,
                        float(segment["capture_start_ms"]),
                        float(segment["capture_end_ms"]),
                        float(segment["source_start_ms"]),
                        float(segment["source_end_ms"]),
                        segment.get("text", "").strip(),
                        segment.get("speaker"),
                        segment.get("language"),
                        segment.get("confidence"),
                        json.dumps(segment.get("words", []), separators=(",", ":")),
                        model_id,
                        now,
                        now,
                    ),
                )
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, source["session_id"]),
            )
        return len(segment_list)

    def list_segments(
        self,
        session_id: str,
        *,
        source_id: str | None = None,
        offset: int = 0,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        if source_id:
            return self.db.query_all(
                """
                SELECT seg.*, src.name AS source_name, src.kind AS source_kind
                FROM transcript_segments seg
                JOIN sources src ON src.id = seg.source_id
                WHERE seg.session_id = ? AND seg.source_id = ?
                ORDER BY seg.source_start_ms, seg.ordinal
                LIMIT ? OFFSET ?
                """,
                (session_id, source_id, limit, offset),
            )
        return self.db.query_all(
            """
            SELECT seg.*, src.name AS source_name, src.kind AS source_kind
            FROM transcript_segments seg
            JOIN sources src ON src.id = seg.source_id
            WHERE seg.session_id = ?
            ORDER BY seg.source_start_ms, src.created_at, seg.ordinal
            LIMIT ? OFFSET ?
            """,
            (session_id, limit, offset),
        )

    def get_segment(self, segment_id: str) -> dict[str, Any]:
        segment = self.db.query_one(
            "SELECT * FROM transcript_segments WHERE id = ?", (segment_id,)
        )
        if not segment:
            raise NotFoundError(f"Transcript segment {segment_id} was not found")
        return segment

    def update_segment(
        self, segment_id: str, *, text: str, speaker: str | None
    ) -> dict[str, Any]:
        now = utc_now()
        with self.db.transaction() as connection:
            segment = connection.execute(
                "SELECT session_id FROM transcript_segments WHERE id = ?", (segment_id,)
            ).fetchone()
            if not segment:
                raise NotFoundError(f"Transcript segment {segment_id} was not found")
            connection.execute(
                """
                UPDATE transcript_segments SET text = ?, speaker = ?, updated_at = ?
                WHERE id = ?
                """,
                (text, speaker, now, segment_id),
            )
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, segment["session_id"]),
            )
        return self.get_segment(segment_id)

    def search_segments(self, session_id: str, query: str) -> list[dict[str, Any]]:
        cleaned = " ".join(part for part in query.strip().split() if part)
        if not cleaned:
            return []
        try:
            return self.db.query_all(
                """
                SELECT seg.*, src.name AS source_name,
                       snippet(transcript_fts, 2, '<mark>', '</mark>', '…', 12) AS snippet
                FROM transcript_fts
                JOIN transcript_segments seg ON seg.id = transcript_fts.segment_id
                JOIN sources src ON src.id = seg.source_id
                WHERE transcript_fts MATCH ? AND transcript_fts.session_id = ?
                ORDER BY rank LIMIT 100
                """,
                (cleaned, session_id),
            )
        except sqlite3.OperationalError:
            return self.db.query_all(
                """
                SELECT seg.*, src.name AS source_name, seg.text AS snippet
                FROM transcript_segments seg
                JOIN sources src ON src.id = seg.source_id
                WHERE seg.session_id = ? AND lower(seg.text) LIKE lower(?)
                ORDER BY seg.source_start_ms LIMIT 100
                """,
                (session_id, f"%{cleaned}%"),
            )

    # Demo ---------------------------------------------------------------------
    def seed_demo(self, session_id: str) -> None:
        if self.list_sources(session_id):
            return
        source = self.create_source(
            session_id=session_id,
            kind="file",
            name="Demo: accelerated lecture capture",
            original_name="demo-lecture.mp4",
            mime_type="video/mp4",
            duration_ms=92_500,
            sample_rate=48_000,
            channels=2,
            codec="aac",
            playback_rate=2.0,
            metadata={
                "demo": True,
                "description": "Seed data demonstrating source/capture timestamp mapping.",
                "source_duration_ms": 185_000,
            },
        )
        demo_lines = [
            (0, 13_500, "Every transcription session begins with a source that remains independently identifiable.", "Speaker 1", 0.97),
            (14_000, 31_000, "Files can be decoded directly, while application audio is captured from the selected Windows process tree.", "Speaker 1", 0.95),
            (32_000, 49_500, "The workbench keeps both capture time and original media time, even when playback is running at two times speed.", "Speaker 1", 0.98),
            (51_000, 71_000, "That separation lets subtitles, search results, and exported notes point back to the correct position in the source.", "Speaker 1", 0.96),
            (74_000, 92_000, "Long files currently run as whole-source jobs; chunk-level resume is intentionally tracked as the next reliability milestone.", "Speaker 1", 0.94),
            (95_000, 117_000, "A fast model can perform a first pass, and low confidence segments can later be reprocessed with a more accurate model.", "Speaker 1", 0.93),
            (120_000, 143_000, "Music uses a different profile because vocals, instruments, reverb, and overlapping singers change the recognition problem.", "Speaker 2", 0.91),
            (146_000, 166_000, "Each transcript segment keeps its source, model, speaker label, confidence, and normalized timestamp.", "Speaker 2", 0.97),
            (168_000, 184_000, "The result is a local media transcription workbench rather than a disposable speech to text box.", "Speaker 2", 0.98),
        ]
        segments = []
        for start, end, text, speaker, confidence in demo_lines:
            # The source was acquired at 2x. Source time is twice capture time.
            capture_start = start / 2
            capture_end = end / 2
            words = []
            tokens = text.split()
            duration = max(1.0, end - start)
            for index, token in enumerate(tokens):
                word_start = start + duration * index / len(tokens)
                word_end = start + duration * (index + 1) / len(tokens)
                words.append(
                    {
                        "word": token,
                        "source_start_ms": word_start,
                        "source_end_ms": word_end,
                        "capture_start_ms": word_start / 2,
                        "capture_end_ms": word_end / 2,
                        "confidence": confidence,
                    }
                )
            segments.append(
                {
                    "capture_start_ms": capture_start,
                    "capture_end_ms": capture_end,
                    "source_start_ms": start,
                    "source_end_ms": end,
                    "text": text,
                    "speaker": speaker,
                    "language": "en",
                    "confidence": confidence,
                    "words": words,
                }
            )
        self.replace_source_segments(source["id"], segments, model_id="demo-seed-v1")
