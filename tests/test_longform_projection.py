from __future__ import annotations

from pathlib import Path

import pytest

from media_transcriber.database import Database
from media_transcriber.longform import LongFormConflictError, LongFormStore
from media_transcriber.longform_projection import LongFormTranscriptProjector
from media_transcriber.repository import Repository


@pytest.fixture
def projection_workspace(tmp_path: Path):
    database = Database(tmp_path / "workspace.sqlite3")
    repository = Repository(database)
    session = repository.create_session("projection")
    source = repository.create_source(
        session_id=session["id"],
        kind="file",
        name="source",
        duration_ms=60_000,
        playback_rate=1.0,
    )
    store = LongFormStore(database)
    projector = LongFormTranscriptProjector(database)
    try:
        yield database, repository, store, projector, session, source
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


def make_lineage(store: LongFormStore, source: dict, *, force_new: bool = False) -> tuple[str, str]:
    selection = store.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="source-sha",
        duration_ms=source["duration_ms"],
        options=options(),
        force_new=force_new,
    )
    chunk = store.list_chunks(selection.lineage["id"])[0]
    return selection.lineage["id"], chunk["id"]


def segment(chunk_id: str, *, text: str = "generated transcript") -> dict:
    return {
        "chunk_id": chunk_id,
        "capture_start_ms": 0,
        "capture_end_ms": 1_000,
        "source_start_ms": 0,
        "source_end_ms": 1_000,
        "text": text,
        "speaker": "Speaker 1",
        "language": "en",
        "confidence": 0.91,
        "words": [],
        "provenance": {"engine": "demo"},
    }


def test_partial_projection_is_searchable_and_carries_lineage_provenance(projection_workspace):
    _, repository, store, projector, session, source = projection_workspace
    lineage_id, chunk_id = make_lineage(store, source)

    result = projector.project(
        lineage_id,
        [segment(chunk_id)],
        model_id="demo-v1",
        complete=False,
    )

    assert result.segment_count == 1
    assert result.preserved_manual_count == 0
    assert result.complete is False
    projected = repository.list_segments(session["id"], source_id=source["id"])[0]
    assert projected["lineage_id"] == lineage_id
    assert projected["chunk_id"] == chunk_id
    assert projected["is_partial"] == 1
    assert projected["provenance"]["projection_schema"] == "longform-projection-v1"
    assert projected["provenance"]["generated_text"] == "generated transcript"
    assert repository.search_segments(session["id"], "generated")


def test_exact_key_manual_correction_survives_same_lineage_reprojection(projection_workspace):
    _, repository, store, projector, session, source = projection_workspace
    lineage_id, chunk_id = make_lineage(store, source)
    projector.project(
        lineage_id,
        [segment(chunk_id)],
        model_id="demo-v1",
        complete=False,
    )
    existing = repository.list_segments(session["id"], source_id=source["id"])[0]
    repository.update_segment(
        existing["id"],
        text="human corrected transcript",
        speaker="Narrator",
    )

    result = projector.project(
        lineage_id,
        [segment(chunk_id, text="new generated transcript")],
        model_id="demo-v1",
        complete=True,
    )

    assert result.preserved_manual_count == 1
    projected = repository.list_segments(session["id"], source_id=source["id"])[0]
    assert projected["id"] == existing["id"]
    assert projected["text"] == "human corrected transcript"
    assert projected["speaker"] == "Narrator"
    assert projected["is_partial"] == 0
    assert projected["provenance"]["generated_text"] == "new generated transcript"
    assert projected["provenance"]["complete"] is True


def test_new_lineage_refuses_to_silently_erase_manual_correction(projection_workspace):
    _, repository, store, projector, session, source = projection_workspace
    first_lineage, first_chunk = make_lineage(store, source)
    projector.project(
        first_lineage,
        [segment(first_chunk)],
        model_id="demo-v1",
        complete=True,
    )
    existing = repository.list_segments(session["id"], source_id=source["id"])[0]
    repository.update_segment(existing["id"], text="manual", speaker="Editor")

    second_lineage, second_chunk = make_lineage(store, source, force_new=True)
    with pytest.raises(LongFormConflictError, match="manual corrections"):
        projector.project(
            second_lineage,
            [segment(second_chunk, text="replacement")],
            model_id="demo-v2",
            complete=True,
        )

    unchanged = repository.list_segments(session["id"], source_id=source["id"])[0]
    assert unchanged["id"] == existing["id"]
    assert unchanged["text"] == "manual"
    assert unchanged["lineage_id"] == first_lineage


def test_explicit_manual_overwrite_allows_new_lineage_projection(projection_workspace):
    _, repository, store, projector, session, source = projection_workspace
    first_lineage, first_chunk = make_lineage(store, source)
    projector.project(
        first_lineage,
        [segment(first_chunk)],
        model_id="demo-v1",
        complete=True,
    )
    existing = repository.list_segments(session["id"], source_id=source["id"])[0]
    repository.update_segment(existing["id"], text="manual", speaker="Editor")

    second_lineage, second_chunk = make_lineage(store, source, force_new=True)
    result = projector.project(
        second_lineage,
        [segment(second_chunk, text="replacement")],
        model_id="demo-v2",
        complete=True,
        allow_manual_overwrite=True,
    )

    assert result.preserved_manual_count == 0
    projected = repository.list_segments(session["id"], source_id=source["id"])[0]
    assert projected["text"] == "replacement"
    assert projected["lineage_id"] == second_lineage
    assert projected["id"] != existing["id"]


def test_invalid_projection_fails_before_mutating_existing_transcript(projection_workspace):
    _, repository, store, projector, session, source = projection_workspace
    lineage_id, chunk_id = make_lineage(store, source)
    projector.project(
        lineage_id,
        [segment(chunk_id)],
        model_id="demo-v1",
        complete=False,
    )
    existing = repository.list_segments(session["id"], source_id=source["id"])[0]

    invalid = [
        segment(chunk_id, text="first"),
        {
            **segment(chunk_id, text="overlap"),
            "capture_start_ms": 900,
            "capture_end_ms": 1_500,
            "source_start_ms": 900,
            "source_end_ms": 1_500,
        },
    ]
    with pytest.raises(ValueError, match="monotonic"):
        projector.project(
            lineage_id,
            invalid,
            model_id="demo-v1",
            complete=False,
        )

    unchanged = repository.list_segments(session["id"], source_id=source["id"])[0]
    assert unchanged["id"] == existing["id"]
    assert unchanged["text"] == existing["text"]


def test_stale_lineage_cannot_project_over_newer_authoritative_lineage(projection_workspace):
    _, repository, store, projector, session, source = projection_workspace
    first_lineage, first_chunk = make_lineage(store, source)
    second_lineage, second_chunk = make_lineage(store, source, force_new=True)
    with pytest.raises(LongFormConflictError, match="newer lineage"):
        projector.project(first_lineage, [segment(first_chunk)], model_id="demo", complete=True)
    projector.project(second_lineage, [segment(second_chunk)], model_id="demo", complete=True)
    assert repository.list_segments(session["id"], source_id=source["id"])[0]["lineage_id"] == second_lineage


def test_recovery_rebuilds_accepted_chunks_into_transcript_and_fts(projection_workspace):
    _, repository, store, projector, session, source = projection_workspace
    lineage_id, chunk_id = make_lineage(store, source)
    claimed = store.claim_next_chunk(lineage_id)
    assert claimed and claimed["id"] == chunk_id
    store.complete_chunk(chunk_id, result={"segments": [segment(chunk_id, text="recovered searchable transcript")]})

    rebuilt = projector.rebuild_authoritative(store)

    assert rebuilt == {"rebuilt": 1, "manual_conflicts": 0}
    projected = repository.list_segments(session["id"], source_id=source["id"])
    assert projected[0]["lineage_id"] == lineage_id
    assert repository.search_segments(session["id"], "recovered searchable")
