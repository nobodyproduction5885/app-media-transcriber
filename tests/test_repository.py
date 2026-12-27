from __future__ import annotations

import pytest

from media_transcriber.repository import ConflictError, Repository


def test_session_source_transcript_roundtrip(repository: Repository):
    session = repository.create_session("Test")
    source = repository.create_source(
        session_id=session["id"],
        kind="file",
        name="Speech",
        duration_ms=10_000,
        playback_rate=2,
    )
    count = repository.replace_source_segments(
        source["id"],
        [
            {
                "capture_start_ms": 0,
                "capture_end_ms": 1000,
                "source_start_ms": 0,
                "source_end_ms": 2000,
                "text": "Local transcription test",
                "speaker": "A",
                "language": "en",
                "confidence": 0.9,
                "words": [],
            }
        ],
        model_id="test-model",
    )
    assert count == 1
    segments = repository.list_segments(session["id"])
    assert segments[0]["source_end_ms"] == 2000
    assert (
        repository.search_segments(session["id"], "transcription")[0]["id"]
        == segments[0]["id"]
    )


def test_update_segment_refreshes_search_index_and_session_activity(
    repository: Repository,
):
    session = repository.create_session("Test")
    source = repository.create_source(
        session_id=session["id"], kind="file", name="Speech"
    )
    repository.replace_source_segments(
        source["id"],
        [
            {
                "capture_start_ms": 0,
                "capture_end_ms": 1,
                "source_start_ms": 0,
                "source_end_ms": 1,
                "text": "alpha",
                "words": [],
            }
        ],
        model_id="test",
    )
    before = repository.get_session(session["id"])["updated_at"]
    segment = repository.list_segments(session["id"])[0]
    repository.update_segment(segment["id"], text="beta", speaker="B")
    after = repository.get_session(session["id"])["updated_at"]
    assert repository.search_segments(session["id"], "alpha") == []
    assert repository.search_segments(session["id"], "beta")[0]["speaker"] == "B"
    assert after >= before


def test_orphaned_capture_recovery(repository: Repository):
    session = repository.create_session("Capture recovery")
    source = repository.create_source(
        session_id=session["id"],
        kind="application",
        name="Interrupted capture",
        status="capturing",
    )
    assert repository.recover_orphaned_captures() == 1
    recovered = repository.get_source(source["id"])
    assert recovered["status"] == "error"
    assert recovered["metadata"]["interrupted"] is True


def test_duplicate_active_job_is_rejected_atomically(repository: Repository):
    session = repository.create_session("Jobs")
    source = repository.create_source(
        session_id=session["id"], kind="file", name="Source"
    )
    first = repository.create_job(
        session_id=session["id"],
        source_id=source["id"],
        job_type="transcribe",
        engine="demo",
        options={},
    )
    with pytest.raises(ConflictError, match=first["id"]):
        repository.create_job(
            session_id=session["id"],
            source_id=source["id"],
            job_type="transcribe",
            engine="demo",
            options={},
        )
    repository.update_job(first["id"], status="completed", finished=True)
    second = repository.create_job(
        session_id=session["id"],
        source_id=source["id"],
        job_type="transcribe",
        engine="demo",
        options={},
    )
    assert second["status"] == "queued"


def test_delete_guards_active_jobs_and_cascades_derived_sources(
    repository: Repository,
):
    session = repository.create_session("Deletion")
    parent = repository.create_source(
        session_id=session["id"], kind="file", name="Parent"
    )
    child = repository.create_source(
        session_id=session["id"],
        kind="derived_channel",
        name="Child",
        metadata={"parent_source_id": parent["id"], "channel_index": 0},
    )
    job = repository.create_job(
        session_id=session["id"],
        source_id=child["id"],
        job_type="transcribe",
        engine="demo",
        options={},
    )
    with pytest.raises(ConflictError, match=job["id"]):
        repository.delete_source_tree(parent["id"])
    repository.update_job(job["id"], status="cancelled", finished=True)
    deleted = repository.delete_source_tree(parent["id"])
    assert {item["id"] for item in deleted} == {parent["id"], child["id"]}
    assert repository.list_sources(session["id"]) == []


def test_delete_session_rejects_active_work(repository: Repository):
    session = repository.create_session("Deletion")
    source = repository.create_source(
        session_id=session["id"], kind="file", name="Source"
    )
    job = repository.create_job(
        session_id=session["id"],
        source_id=source["id"],
        job_type="transcribe",
        engine="demo",
        options={},
    )
    with pytest.raises(ConflictError, match=job["id"]):
        repository.delete_session(session["id"])


def test_session_aggregation_counts_without_child_table_multiplication(
    repository: Repository,
):
    session = repository.create_session("Aggregate")
    for source_number in range(3):
        source = repository.create_source(
            session_id=session["id"], kind="file", name=f"Source {source_number}"
        )
        repository.replace_source_segments(
            source["id"],
            [
                {
                    "capture_start_ms": segment_number,
                    "capture_end_ms": segment_number + 1,
                    "source_start_ms": segment_number,
                    "source_end_ms": segment_number + 1,
                    "text": f"segment {segment_number}",
                    "words": [],
                }
                for segment_number in range(4)
            ],
            model_id="test",
        )
        job = repository.create_job(
            session_id=session["id"],
            source_id=source["id"],
            job_type="transcribe",
            engine="demo",
            options={},
        )
        repository.update_job(job["id"], status="completed", finished=True)
    aggregate = repository.list_sessions()[0]
    assert aggregate["source_count"] == 3
    assert aggregate["segment_count"] == 12


def test_repository_rejects_blank_required_text(repository: Repository):
    with pytest.raises(ValueError, match="cannot be blank"):
        repository.create_session("   ")


def test_delete_source_and_session_reject_active_capture(repository: Repository):
    session = repository.create_session("Capture deletion")
    source = repository.create_source(
        session_id=session["id"],
        kind="application",
        name="Live source",
        status="capturing",
    )
    with pytest.raises(ConflictError, match=source["id"]):
        repository.delete_source_tree(source["id"])
    with pytest.raises(ConflictError, match=source["id"]):
        repository.delete_session(session["id"])

    repository.update_source(source["id"], status="error")
    deleted = repository.delete_session(session["id"])
    assert [item["id"] for item in deleted] == [source["id"]]
