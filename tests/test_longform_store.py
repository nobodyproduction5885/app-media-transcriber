from __future__ import annotations

from pathlib import Path

import pytest

from media_transcriber.database import Database
from media_transcriber.longform import (
    LongFormConflictError,
    LongFormNotFoundError,
    LongFormStore,
)
from media_transcriber.repository import Repository


@pytest.fixture
def store(tmp_path: Path):
    database = Database(tmp_path / "workspace.sqlite3")
    repository = Repository(database)
    session = repository.create_session("Long form")
    source = repository.create_source(
        session_id=session["id"],
        kind="file",
        name="Ten hour source",
        duration_ms=36_000_000,
        playback_rate=1.0,
    )
    longform = LongFormStore(database)
    try:
        yield longform, repository, source
    finally:
        database.close_thread_connection()


def options(**overrides):
    value = {
        "engine": "demo",
        "model": "small",
        "language": "en",
        "playback_rate": 1.0,
        "normalize_speed": True,
        "diarize": False,
        "vad_filter": True,
        "compute_type": "auto",
        "device": "auto",
        "initial_prompt": None,
        "chunk_duration_seconds": 900,
        "chunk_overlap_seconds": 10,
        "max_chunk_attempts": 2,
    }
    value.update(overrides)
    return value

def test_create_and_resume_reuses_compatible_lineage(store):
    longform, _, source = store
    first = longform.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="abc",
        duration_ms=source["duration_ms"],
        options=options(),
    )
    second = longform.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="abc",
        duration_ms=source["duration_ms"],
        options=options(max_chunk_attempts=5),
    )
    assert first.reused is False
    assert first.created_chunk_count == 40
    assert second.reused is True
    assert second.lineage["id"] == first.lineage["id"]
    assert {item["max_attempts"] for item in longform.list_chunks(first.lineage["id"])} == {5}

def test_force_new_lineage_preserves_compatibility_fingerprint(store):
    longform, _, source = store
    first = longform.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="abc",
        duration_ms=source["duration_ms"],
        options=options(),
    )
    forced = longform.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="abc",
        duration_ms=source["duration_ms"],
        options=options(),
        force_new=True,
    )
    assert forced.reused is False
    assert forced.lineage["id"] != first.lineage["id"]
    assert forced.lineage["pipeline_fingerprint"] == first.lineage["pipeline_fingerprint"]
    assert forced.lineage["instance_key"] != first.lineage["instance_key"]

def test_model_change_creates_new_compatible_family(store):
    longform, _, source = store
    first = longform.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="abc",
        duration_ms=source["duration_ms"],
        options=options(model="small"),
    )
    second = longform.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="abc",
        duration_ms=source["duration_ms"],
        options=options(model="medium"),
    )
    assert first.lineage["id"] != second.lineage["id"]
    assert first.lineage["pipeline_fingerprint"] != second.lineage["pipeline_fingerprint"]

def test_claim_complete_progress_and_idempotency(store):
    longform, _, source = store
    selection = longform.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="abc",
        duration_ms=1_800_000,
        options=options(),
    )
    lineage_id = selection.lineage["id"]
    chunk = longform.claim_next_chunk(lineage_id)
    assert chunk is not None
    assert chunk["status"] == "running"
    assert chunk["attempts"] == 1
    summary = longform.complete_chunk(
        chunk["id"],
        result={"segments": []},
    )
    assert summary["status"] == "partial"
    assert summary["completed_chunks"] == 1
    assert summary["coverage"] == 0.5
    again = longform.complete_chunk(chunk["id"], result={"segments": []})
    assert again["completed_chunks"] == 1

def test_automatic_retry_then_exhaustion(store):
    longform, _, source = store
    selection = longform.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="abc",
        duration_ms=60_000,
        options=options(chunk_duration_seconds=30, chunk_overlap_seconds=1, max_chunk_attempts=2),
    )
    lineage_id = selection.lineage["id"]
    first = longform.claim_next_chunk(lineage_id)
    assert first is not None
    summary = longform.fail_chunk(first["id"], error="transient")
    assert summary["pending_chunks"] == 2
    second_attempt = longform.claim_next_chunk(lineage_id)
    assert second_attempt is not None and second_attempt["id"] == first["id"]
    summary = longform.fail_chunk(second_attempt["id"], error="again")
    assert summary["failed_chunks"] == 1
    assert summary["status"] == "pending"
    assert summary["pending_chunks"] == 1

def test_cancel_and_operator_retry_preserve_attempt_evidence(store):
    longform, _, source = store
    selection = longform.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="abc",
        duration_ms=30_000,
        options=options(chunk_duration_seconds=30, chunk_overlap_seconds=1),
    )
    lineage_id = selection.lineage["id"]
    chunk = longform.claim_next_chunk(lineage_id)
    assert chunk is not None
    cancelled = longform.cancel_chunk(chunk["id"])
    assert cancelled["cancelled_chunks"] == 1
    retried = longform.retry_failed(lineage_id, include_cancelled=True, max_attempts=4)
    assert retried["pending_chunks"] == 1
    updated = longform.list_chunks(lineage_id)[0]
    assert updated["attempts"] == 1
    assert updated["max_attempts"] == 4

def test_restart_recovery_requeues_or_exhausts(store):
    longform, _, source = store
    first = longform.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="first",
        duration_ms=30_000,
        options=options(chunk_duration_seconds=30, chunk_overlap_seconds=1, max_chunk_attempts=2),
    )
    second = longform.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="second",
        duration_ms=30_000,
        options=options(chunk_duration_seconds=30, chunk_overlap_seconds=1, max_chunk_attempts=1),
    )
    with longform.db.transaction() as connection:
        connection.execute("UPDATE transcription_chunks SET status = 'running', attempts = 1 WHERE lineage_id = ?",
                           (first.lineage["id"],))
    assert longform.claim_next_chunk(second.lineage["id"])
    recovered = longform.recover_interrupted()
    assert recovered == {"recovered": 1, "exhausted": 1}
    assert longform.list_chunks(first.lineage["id"])[0]["status"] == "pending"
    assert longform.list_chunks(second.lineage["id"])[0]["status"] == "failed"

def test_cache_cleanup_rejects_active_source_job(store, tmp_path: Path):
    longform, repository, source = store
    selection = longform.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="abc",
        duration_ms=30_000,
        options=options(chunk_duration_seconds=30, chunk_overlap_seconds=1),
    )
    chunk = longform.list_chunks(selection.lineage["id"])[0]
    cache = tmp_path / "chunk.wav"
    longform.set_chunk_cache_path(chunk["id"], cache)
    repository.create_job(
        session_id=source["session_id"],
        source_id=source["id"],
        job_type="transcribe",
        engine="demo",
        options={},
    )
    with pytest.raises(LongFormConflictError):
        longform.cleanup_cache(selection.lineage["id"], cache_root=tmp_path)

def test_cache_cleanup_deletes_then_detaches_paths(store, tmp_path: Path):
    longform, _, source = store
    selection = longform.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="abc",
        duration_ms=30_000,
        options=options(chunk_duration_seconds=30, chunk_overlap_seconds=1),
    )
    chunk = longform.list_chunks(selection.lineage["id"])[0]
    cache = tmp_path / "chunk.wav"
    cache.write_bytes(b"cache")
    longform.set_chunk_cache_path(chunk["id"], cache)
    detached = longform.cleanup_cache(selection.lineage["id"], cache_root=tmp_path)
    assert detached["removed"] == 1
    assert not cache.exists()
    assert longform.list_chunks(selection.lineage["id"])[0]["cache_path"] is None

def test_missing_lineage_and_chunk_raise_explicit_errors(store):
    longform, _, _ = store
    with pytest.raises(LongFormNotFoundError):
        longform.get_lineage("missing")
    with pytest.raises(LongFormNotFoundError):
        longform.complete_chunk("missing", result={})

def test_resume_false_creates_distinct_compatible_lineages(store):
    longform, _, source = store
    first = longform.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="same-source",
        duration_ms=60_000,
        options=options(chunk_duration_seconds=30),
        resume=False,
    )
    second = longform.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="same-source",
        duration_ms=60_000,
        options=options(chunk_duration_seconds=30),
        resume=False,
    )
    assert first.lineage["id"] != second.lineage["id"]
    assert first.lineage["pipeline_fingerprint"] == second.lineage["pipeline_fingerprint"]
    assert first.reused is False
    assert second.reused is False

def test_cancelled_chunk_does_not_consume_attempt_and_resumes_automatically(store):
    longform, _, source = store
    selection = longform.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="cancel-source",
        duration_ms=60_000,
        options=options(chunk_duration_seconds=30, max_chunk_attempts=1),
    )
    claimed = longform.claim_next_chunk(selection.lineage["id"])
    assert claimed is not None
    assert claimed["attempts"] == 1
    longform.cancel_chunk(claimed["id"], reason="operator cancelled")
    cancelled = longform.list_chunks(selection.lineage["id"])[0]
    assert cancelled["status"] == "cancelled"
    assert cancelled["attempts"] == 1
    assert cancelled["failure_attempts"] == 0

    resumed = longform.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="cancel-source",
        duration_ms=60_000,
        options=options(chunk_duration_seconds=30, max_chunk_attempts=1),
        resume=True,
    )
    assert resumed.reused is True
    assert longform.list_chunks(selection.lineage["id"])[0]["status"] == "pending"

