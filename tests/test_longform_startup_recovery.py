from __future__ import annotations

from media_transcriber.app import create_app
from media_transcriber.database import Database
from media_transcriber.longform import LongFormStore
from media_transcriber.repository import Repository


def test_application_startup_reprojects_accepted_chunk(settings):
    database = Database(settings.database_path)
    repository = Repository(database)
    session = repository.create_session("recovery")
    source = repository.create_source(
        session_id=session["id"], kind="file", name="source", duration_ms=30_000
    )
    store = LongFormStore(database)
    selection = store.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="recovery-source",
        duration_ms=30_000,
        options={"engine": "demo", "model": "small", "chunk_duration_seconds": 30,
                 "chunk_overlap_seconds": 1, "max_chunk_attempts": 2},
    )
    chunk = store.claim_next_chunk(selection.lineage["id"])
    assert chunk is not None
    store.complete_chunk(
        chunk["id"],
        result={"segments": [{
            "chunk_id": chunk["id"], "capture_start_ms": 0, "capture_end_ms": 1_000,
            "source_start_ms": 0, "source_end_ms": 1_000,
            "text": "recovered at startup", "speaker": None, "language": "en",
            "confidence": 1.0, "words": [], "provenance": {},
        }]},
    )
    database.close_all_connections()

    app = create_app(settings, seed_demo=False)
    try:
        assert app.state.longform_projection_recovery == {"rebuilt": 1, "manual_conflicts": 0}
        assert app.state.repository.search_segments(session["id"], "recovered startup")
    finally:
        app.state.jobs.shutdown()
        app.state.database.close_all_connections()
