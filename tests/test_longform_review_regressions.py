from __future__ import annotations

import json
from pathlib import Path

import pytest

from media_transcriber.database import Database
from media_transcriber.longform import LongFormConflictError, LongFormStore
from media_transcriber.repository import Repository


@pytest.fixture
def workspace(tmp_path: Path):
    database = Database(tmp_path / "workspace.sqlite3")
    repository = Repository(database)
    session = repository.create_session("review regressions")
    source = repository.create_source(
        session_id=session["id"],
        kind="file",
        name="source",
        duration_ms=60_000,
        playback_rate=1.0,
    )
    store = LongFormStore(database)
    try:
        yield database, repository, store, session, source
    finally:
        database.close_thread_connection()


def options() -> dict:
    return {
        "engine": "demo",
        "model": "small",
        "language": "en",
        "playback_rate": 1.0,
        "normalize_speed": True,
        "diarize": False,
        "vad_filter": True,
        "compute_type": "auto",
        "device": "auto",
        "chunk_duration_seconds": 30,
        "chunk_overlap_seconds": 1,
        "max_chunk_attempts": 2,
    }


def test_job_attachment_is_idempotent_but_cannot_be_reassigned(workspace):
    _, repository, store, _, source = workspace
    first = store.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="same-source",
        duration_ms=60_000,
        options=options(),
        force_new=True,
    )
    second = store.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="same-source",
        duration_ms=60_000,
        options=options(),
        force_new=True,
    )
    job = repository.create_job(
        session_id=source["session_id"],
        source_id=source["id"],
        job_type="transcribe",
        engine="demo",
        options={},
    )

    store.attach_job(job["id"], first.lineage["id"])
    store.attach_job(job["id"], first.lineage["id"])
    assert repository.get_job(job["id"])["lineage_id"] == first.lineage["id"]

    with pytest.raises(LongFormConflictError):
        store.attach_job(job["id"], second.lineage["id"])
    assert repository.get_job(job["id"])["lineage_id"] == first.lineage["id"]


def test_additive_provenance_json_is_deserialized(workspace):
    database, repository, store, session, source = workspace
    repository.replace_source_segments(
        source["id"],
        [
            {
                "capture_start_ms": 0,
                "capture_end_ms": 1_000,
                "source_start_ms": 0,
                "source_end_ms": 1_000,
                "text": "provenance",
                "speaker": None,
                "language": "en",
                "confidence": 0.9,
                "words": [],
            }
        ],
        model_id="demo",
    )
    with database.transaction() as connection:
        segment = connection.execute(
            "SELECT id FROM transcript_segments WHERE source_id = ?",
            (source["id"],),
        ).fetchone()
        assert segment is not None
        connection.execute(
            "UPDATE transcript_segments SET lineage_id = ?, chunk_id = ?, "
            "is_partial = 1, provenance_json = ? WHERE id = ?",
            (
                "lineage-1",
                "chunk-1",
                json.dumps({"engine": "demo", "chunk_index": 0}),
                segment["id"],
            ),
        )
        row = connection.execute(
            "SELECT * FROM transcript_segments WHERE id = ?", (segment["id"],)
        ).fetchone()
        assert row is not None
        decoded = store._deserialize_row(row)

    assert decoded["lineage_id"] == "lineage-1"
    assert decoded["chunk_id"] == "chunk-1"
    assert decoded["is_partial"] == 1
    assert decoded["provenance"] == {"engine": "demo", "chunk_index": 0}
    assert repository.list_segments(session["id"], source_id=source["id"])[0]["id"] == segment["id"]
