from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .database import Database, new_id, utc_now
from .longform_base import (
    LongFormConflictError, LongFormNotFoundError, authoritative_lineage, require_authoritative,
)

_PROJECTION_SCHEMA = "longform-projection-v1"


class ManualCorrectionConflict(LongFormConflictError):
    """A projection would discard a correction without matching approval."""


@dataclass(frozen=True, slots=True)
class ProjectionResult:
    lineage_id: str
    source_id: str
    segment_count: int
    preserved_manual_count: int
    complete: bool


class LongFormTranscriptProjector:
    """Transactionally project accepted chunks into the editable transcript.

    The generated transcript is replaceable. A user correction is not. Corrections
    are detected against the last generated text/speaker stored in provenance and
    are retained only when the exact lineage segment key remains present. A new
    lineage or changed timing must explicitly opt into overwriting manual work.
    """

    def __init__(self, database: Database):
        self.db = database

    @staticmethod
    def _manual_revision(row: Any) -> str:
        # IDs and update revision distinguish later edits, including edit/revert.
        value = [row["id"], row["updated_at"], row["text"], row["speaker"]]
        return hashlib.sha256(json.dumps(value, ensure_ascii=False).encode()).hexdigest()

    def overwrite_decision(self, source_id: str) -> dict[str, Any]:
        with self.db.snapshot() as connection:
            manual = {
                row["id"]: self._manual_revision(row)
                for row in connection.execute(
                    "SELECT * FROM transcript_segments WHERE source_id = ?", (source_id,)
                ) if self._is_manual(row)
            }
            latest = authoritative_lineage(connection, source_id)
            lineage_id = latest["id"] if latest else None
            token = hashlib.sha256(json.dumps(
                [source_id, lineage_id, sorted(manual.items())], ensure_ascii=False
            ).encode()).hexdigest()
            return {"source_id": source_id, "lineage_id": lineage_id,
                    "revision": token, "manual_count": len(manual), "approved_manual": manual}

    def recovery_diagnostics(self, source_id: str | None = None) -> list[dict[str, Any]]:
        with self.db.snapshot() as connection:
            rows = self.db.query_all(
                "SELECT source_id, lineage_id, code, recovery_status FROM transcription_recovery"
                + (" WHERE source_id = ?" if source_id else ""),
                (source_id,) if source_id else (),
            )
            for row in rows:
                newest = authoritative_lineage(connection, row["source_id"])
                if not newest or newest["id"] != row["lineage_id"]:
                    row["recovery_status"] = "superseded"
                row["reason"] = (
                    "Manual corrections require a new explicit replacement decision."
                    if row["code"] == "manual_correction_conflict"
                    else "Projection could not be published. Retry the authoritative lineage."
                )
            return rows

    def project(self, lineage_id: str, segments: Iterable[Mapping[str, Any]], *,
                model_id: str, complete: bool, allow_manual_overwrite: bool = False,
                approved_manual: Mapping[str, str] | None = None) -> ProjectionResult:
        try:
            return self._project(lineage_id, segments, model_id=model_id, complete=complete,
                                 allow_manual_overwrite=allow_manual_overwrite,
                                 approved_manual=approved_manual)
        except (LongFormConflictError, ValueError) as exc:
            # This separate transaction survives the failed projection rollback.
            with self.db.transaction() as connection:
                lineage = connection.execute(
                    "SELECT source_id FROM transcription_lineages WHERE id = ?", (lineage_id,)
                ).fetchone()
                if lineage:
                    connection.execute(
                        """INSERT INTO transcription_recovery VALUES (?, ?, ?, 'blocked', ?)
                        ON CONFLICT(lineage_id) DO UPDATE SET code = excluded.code,
                            recovery_status = 'blocked', updated_at = excluded.updated_at""",
                        (lineage_id, lineage["source_id"], "manual_correction_conflict"
                         if isinstance(exc, ManualCorrectionConflict) else "projection_failed", utc_now()),
                    )
            raise

    def _project(
        self,
        lineage_id: str,
        segments: Iterable[Mapping[str, Any]],
        *,
        model_id: str,
        complete: bool,
        allow_manual_overwrite: bool = False,
        approved_manual: Mapping[str, str] | None = None,
    ) -> ProjectionResult:
        model_id = str(model_id).strip()
        if not model_id:
            raise ValueError("model_id cannot be blank")
        prepared = self._prepare_segments(lineage_id, segments)
        now = utc_now()

        with self.db.transaction() as connection:
            lineage = connection.execute(
                """
                SELECT id, session_id, source_id
                FROM transcription_lineages WHERE id = ?
                """,
                (lineage_id,),
            ).fetchone()
            if not lineage:
                raise LongFormNotFoundError(f"Lineage {lineage_id} was not found")
            require_authoritative(connection, lineage)

            existing = connection.execute(
                "SELECT * FROM transcript_segments WHERE source_id = ? ORDER BY ordinal",
                (lineage["source_id"],),
            ).fetchall()
            # Boolean permission is only for this atomic projector call. Jobs
            # supply a revision map captured at submission, never a continuing flag.
            approved = dict(approved_manual or {})
            if allow_manual_overwrite:
                approved = {row["id"]: self._manual_revision(row)
                            for row in existing if self._is_manual(row)}
            manual_by_key: dict[str, Any] = {}
            unsafe_manual: list[Any] = []
            for row in existing:
                if not self._is_manual(row):
                    continue
                if approved.get(row["id"]) == self._manual_revision(row):
                    continue
                provenance = self._json_object(row["provenance_json"])
                key = str(provenance.get("segment_key") or "")
                if row["lineage_id"] == lineage_id and key:
                    manual_by_key[key] = row
                else:
                    unsafe_manual.append(row)

            new_keys = {item["segment_key"] for item in prepared}
            orphaned_manual = [
                row
                for key, row in manual_by_key.items()
                if key not in new_keys
            ]
            if unsafe_manual or orphaned_manual:
                raise ManualCorrectionConflict(
                    "Transcript contains manual corrections that do not map safely "
                    "to this projection; explicit overwrite is required"
                )

            connection.execute(
                "DELETE FROM transcript_segments WHERE source_id = ?",
                (lineage["source_id"],),
            )
            existing_by_key = {
                self._json_object(row["provenance_json"]).get("segment_key"): row
                for row in existing if row["lineage_id"] == lineage_id
            }
            preserved = 0
            for ordinal, item in enumerate(prepared):
                override = manual_by_key.get(item["segment_key"])
                text = item["text"]
                speaker = item["speaker"]
                prior = existing_by_key.get(item["segment_key"])
                segment_id = str(prior["id"]) if prior else new_id()
                created_at = str(prior["created_at"]) if prior else now
                if override is not None:
                    text = str(override["text"])
                    speaker = override["speaker"]
                    segment_id = str(override["id"])
                    created_at = str(override["created_at"])
                    preserved += 1

                provenance = {
                    **item["provenance"],
                    "projection_schema": _PROJECTION_SCHEMA,
                    "segment_key": item["segment_key"],
                    "lineage_id": lineage_id,
                    "chunk_id": item["chunk_id"],
                    "generated_text": item["text"],
                    "generated_speaker": item["speaker"],
                    "complete": bool(complete),
                }
                connection.execute(
                    """
                    INSERT INTO transcript_segments(
                        id, session_id, source_id, ordinal,
                        capture_start_ms, capture_end_ms,
                        source_start_ms, source_end_ms,
                        text, speaker, language, confidence, words_json,
                        model_id, created_at, updated_at,
                        lineage_id, chunk_id, is_partial, provenance_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        segment_id,
                        lineage["session_id"],
                        lineage["source_id"],
                        ordinal,
                        item["capture_start_ms"],
                        item["capture_end_ms"],
                        item["source_start_ms"],
                        item["source_end_ms"],
                        text,
                        speaker,
                        item["language"],
                        item["confidence"],
                        json.dumps(item["words"], ensure_ascii=False, separators=(",", ":")),
                        model_id,
                        created_at,
                        now,
                        lineage_id,
                        item["chunk_id"],
                        0 if complete else 1,
                        json.dumps(provenance, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
                    ),
                )
            counts = connection.execute(
                """SELECT COUNT(*) AS total, SUM(status = 'completed') AS completed,
                COALESCE(SUM(CASE WHEN status = 'completed'
                    THEN core_end_ms - core_start_ms ELSE 0 END), 0) AS duration
                FROM transcription_chunks WHERE lineage_id = ?""", (lineage_id,)
            ).fetchone()
            connection.execute(
                """INSERT INTO transcript_publications VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET lineage_id = excluded.lineage_id,
                    completed_source_ms = excluded.completed_source_ms,
                    completed_chunks = excluded.completed_chunks, is_complete = excluded.is_complete,
                    updated_at = excluded.updated_at""",
                (lineage["source_id"], lineage_id, counts["duration"], counts["completed"] or 0,
                 int(complete and counts["total"] == counts["completed"]), now),
            )
            connection.execute(
                "UPDATE transcription_recovery SET recovery_status = 'resolved', updated_at = ? WHERE lineage_id = ?",
                (now, lineage_id),
            )
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE id = ?",
                (now, lineage["session_id"]),
            )

        return ProjectionResult(
            lineage_id=lineage_id,
            source_id=str(lineage["source_id"]),
            segment_count=len(prepared),
            preserved_manual_count=preserved,
            complete=bool(complete),
        )

    def rebuild_authoritative(self, store: Any) -> dict[str, int]:
        """Reconcile accepted chunks into transcript/FTS after restart.

        Only the latest lineage for each source may become visible.  Manual
        correction conflicts remain intact and are counted rather than silently
        overwritten during recovery.
        """

        with self.db.snapshot() as connection:
            rows = [authoritative_lineage(connection, row["id"]) for row in
                    connection.execute("SELECT id FROM sources ORDER BY created_at, rowid")]
            rows = [row for row in rows if row is not None]
        rebuilt = 0
        conflicts = 0
        for row in rows:
            lineage = store.get_lineage(str(row["id"]))
            segments = store.reconcile(str(row["id"]))
            if not lineage["completed_chunks"]:
                continue
            try:
                self.project(
                    str(row["id"]),
                    segments,
                    model_id=str(lineage["model"]),
                    complete=bool(lineage["is_complete"]),
                )
            except LongFormConflictError:
                conflicts += 1
            else:
                rebuilt += 1
        return {"rebuilt": rebuilt, "manual_conflicts": conflicts}

    @staticmethod
    def _prepare_segments(
        lineage_id: str,
        segments: Iterable[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        prepared: list[dict[str, Any]] = []
        previous_source_end = 0.0
        previous_capture_end = 0.0
        for raw in segments:
            chunk_id = str(raw.get("chunk_id") or "").strip()
            text = str(raw.get("text") or "").strip()
            if not chunk_id:
                raise ValueError("Every projected segment requires chunk_id provenance")
            if not text:
                raise ValueError("Projected transcript text cannot be blank")
            source_start = float(raw["source_start_ms"])
            source_end = float(raw["source_end_ms"])
            capture_start = float(raw["capture_start_ms"])
            capture_end = float(raw["capture_end_ms"])
            if source_start < previous_source_end or capture_start < previous_capture_end:
                raise ValueError("Projected segments must be monotonic in both clocks")
            if source_end <= source_start or capture_end <= capture_start:
                raise ValueError("Projected segments require positive source and capture spans")
            words = raw.get("words") or []
            if not isinstance(words, list):
                raise ValueError("Projected segment words must be a list")
            key = LongFormTranscriptProjector._segment_key(
                lineage_id=lineage_id,
                chunk_id=chunk_id,
                source_start=source_start,
                source_end=source_end,
            )
            prepared.append(
                {
                    "segment_key": key,
                    "chunk_id": chunk_id,
                    "capture_start_ms": capture_start,
                    "capture_end_ms": capture_end,
                    "source_start_ms": source_start,
                    "source_end_ms": source_end,
                    "text": text,
                    "speaker": raw.get("speaker"),
                    "language": raw.get("language"),
                    "confidence": raw.get("confidence"),
                    "words": words,
                    "provenance": dict(raw.get("provenance") or {}),
                }
            )
            previous_source_end = source_end
            previous_capture_end = capture_end
        return prepared

    @staticmethod
    def _segment_key(
        *,
        lineage_id: str,
        chunk_id: str,
        source_start: float,
        source_end: float,
    ) -> str:
        payload = (
            f"{lineage_id}|{chunk_id}|{source_start:.3f}|{source_end:.3f}"
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _is_manual(row: Any) -> bool:
        provenance = LongFormTranscriptProjector._json_object(row["provenance_json"])
        if provenance.get("projection_schema") == _PROJECTION_SCHEMA:
            return (
                str(row["text"]) != str(provenance.get("generated_text") or "")
                or row["speaker"] != provenance.get("generated_speaker")
            )
        return bool(row["updated_at"] and row["created_at"] and row["updated_at"] != row["created_at"])

    @staticmethod
    def _json_object(raw: Any) -> dict[str, Any]:
        try:
            value = json.loads(raw or "{}")
        except (json.JSONDecodeError, TypeError):
            return {}
        return value if isinstance(value, dict) else {}
