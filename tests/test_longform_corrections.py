from __future__ import annotations

import csv
import io

import pytest

from media_transcriber.longform import LongFormConflictError, LongFormStore
from media_transcriber.longform_projection import LongFormTranscriptProjector
from media_transcriber.services.exports import render_export


OPTIONS = {"engine": "demo", "model": "small", "playback_rate": 1.0,
           "chunk_duration_seconds": 30, "chunk_overlap_seconds": 1}


def source_and_store(repository, duration=60_000):
    session = repository.create_session("Synthetic correction acceptance")
    source = repository.create_source(session_id=session["id"], kind="file",
                                      name="=source A", duration_ms=duration)
    return session, source, LongFormStore(repository.db)


def lineage(store, source, **kwargs):
    return store.create_or_resume_lineage(source_id=source["id"],
        source_fingerprint="synthetic", duration_ms=60_000,
        options=kwargs.pop("options", OPTIONS), **kwargs).lineage["id"]


def accept(store, lineage_id, text="accepted text"):
    chunk = store.claim_next_chunk(lineage_id)
    start = chunk["core_start_ms"]
    segments = [] if text is None else [{"chunk_id": chunk["id"],
        "capture_start_ms": start, "capture_end_ms": start + 1000,
        "source_start_ms": start, "source_end_ms": start + 1000,
        "text": text, "words": []}]
    store.complete_chunk(chunk["id"], result={"segments": segments})
    return chunk


def publish(store, lineage_id):
    return LongFormTranscriptProjector(store.db).project(lineage_id,
        store.reconcile(lineage_id), model_id="demo", complete=store.get_lineage(lineage_id)["is_complete"])


def test_unknown_duration_reads_do_not_plan(repository):
    session, source, store = source_and_store(repository, None)
    summary = store.session_completeness(session["id"])
    assert summary["coverage"] is None
    assert summary["sources"][0]["source_duration_ms"] is None
    assert summary["sources"][0]["duration_known"] is False
    assert not summary["is_complete"]


def test_durable_duration_and_publication_conflict(repository):
    session, source, store = source_and_store(repository)
    first = lineage(store, source)
    accept(store, first)
    accept(store, first)
    publish(store, first)
    row = repository.list_segments(session["id"])[0]
    repository.update_segment(row["id"], text="private manual correction", speaker="Editor")
    second = lineage(store, source, force_new=True)
    accept(store, second)
    accept(store, second)
    with pytest.raises(LongFormConflictError):
        publish(store, second)
    repository.update_source(source["id"], duration_ms=900_000)
    summary = store.session_completeness(session["id"])["sources"][0]
    assert summary["source_duration_ms"] == 60_000
    assert summary["recognition_complete"] is True
    assert summary["is_complete"] is False
    assert summary["published_lineage_id"] == first
    assert summary["publication_status"] == "conflict"
    assert summary["coverage"] == 0


def test_silent_restart_clears_old_generated_text(repository):
    session, source, store = source_and_store(repository)
    first = lineage(store, source)
    accept(store, first)
    publish(store, first)
    second = lineage(store, source, force_new=True)
    accept(store, second, None)
    accept(store, second, None)
    LongFormTranscriptProjector(store.db).rebuild_authoritative(store)
    assert repository.list_segments(session["id"]) == []
    assert not repository.search_segments(session["id"], "accepted")
    assert store.session_completeness(session["id"])["is_complete"]


def test_csv_has_zero_segment_source_evidence(repository):
    session, source, store = source_and_store(repository)
    content, _, _ = render_export("csv", session=session, segments=[],
        completeness=store.session_completeness(session["id"]))
    rows = list(csv.DictReader(io.StringIO(content)))
    evidence = next(row for row in rows if row["record_type"] == "source_status")
    assert evidence["source_id"] == source["id"]
    assert evidence["source"] == "'=source A"
    assert evidence["complete"] == "False"

def test_same_timestamp_uses_one_authoritative_order(repository):
    session, source, store = source_and_store(repository)
    first = lineage(store, source)
    second = lineage(store, source, force_new=True)
    store.db.execute("UPDATE transcription_lineages SET created_at = '2000-01-01T00:00:00Z'")
    assert [item["id"] for item in store.list_lineages(source["id"])] == [second, first]
    assert store.session_completeness(session["id"])["sources"][0]["lineage_id"] == second
    before = store.list_chunks(first)
    with pytest.raises(LongFormConflictError, match="older lineages"):
        store.retry_failed(first)
    with pytest.raises(LongFormConflictError):
        store.claim_next_chunk(first)
    assert store.list_chunks(first) == before
    assert lineage(store, source) == second
    changed = lineage(store, source, options={**OPTIONS, "model": "other"})
    returned = lineage(store, source)
    assert returned not in {first, second, changed}
    assert store.list_lineages(source["id"])[0]["id"] == returned


def test_revision_approval_preserves_later_edits_and_stable_ids(repository):
    session, source, store = source_and_store(repository)
    projector = LongFormTranscriptProjector(store.db)
    first = lineage(store, source)
    accept(store, first)
    publish(store, first)
    row = repository.list_segments(session["id"])[0]
    repository.update_segment(row["id"], text="approved old correction", speaker=None)
    second = lineage(store, source, force_new=True)
    decision = projector.overwrite_decision(source["id"])
    accept(store, second)
    projector.project(second, store.reconcile(second), model_id="demo", complete=False,
                      approved_manual=decision["approved_manual"])
    current = repository.list_segments(session["id"])[0]
    repository.update_segment(current["id"], text="later correction", speaker="Editor")
    accept(store, second)
    # Even accidental reuse of the old decision cannot erase the new revision.
    projector.project(second, store.reconcile(second), model_id="demo", complete=True,
                      approved_manual=decision["approved_manual"])
    final = repository.list_segments(session["id"])[0]
    assert final["id"] == current["id"]
    assert final["text"] == "later correction"
    assert final["speaker"] == "Editor"


def test_edit_between_decision_and_first_projection_fails_closed(repository):
    session, source, store = source_and_store(repository)
    first = lineage(store, source)
    accept(store, first)
    publish(store, first)
    row = repository.list_segments(session["id"])[0]
    repository.update_segment(row["id"], text="approved", speaker=None)
    second = lineage(store, source, force_new=True)
    projector = LongFormTranscriptProjector(store.db)
    decision = projector.overwrite_decision(source["id"])
    repository.update_segment(row["id"], text="later private edit", speaker=None)
    accept(store, second)
    with pytest.raises(LongFormConflictError):
        projector.project(second, store.reconcile(second), model_id="demo", complete=False,
                          approved_manual=decision["approved_manual"])
    assert repository.list_segments(session["id"])[0]["text"] == "later private edit"
    diagnostic = projector.recovery_diagnostics()[0]
    assert set(diagnostic) == {"source_id", "lineage_id", "code", "reason", "recovery_status"}
    assert diagnostic["recovery_status"] == "blocked"
    assert "private" not in str(diagnostic)


def test_cleanup_deletion_failure_preserves_evidence(repository, tmp_path, monkeypatch):
    session, source, store = source_and_store(repository)
    selected = lineage(store, source)
    chunk = accept(store, selected)
    publish(store, selected)
    cache = tmp_path / "cache" / "chunk.wav"
    cache.parent.mkdir()
    cache.write_bytes(b"synthetic cache")
    store.set_chunk_cache_path(chunk["id"], cache)
    from pathlib import Path
    original = Path.unlink
    def fail(path, *args, **kwargs):
        if path == cache:
            raise PermissionError("synthetic locked file")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "unlink", fail)
    result = store.cleanup_cache(selected, cache_root=cache.parent)
    assert result["failed"] == 1
    saved = store.list_chunks(selected)[0]
    assert saved["cache_path"] == str(cache)
    assert saved["cleanup_error"] == "cache_deletion_failed"
    assert repository.search_segments(session["id"], "accepted")
    monkeypatch.setattr(Path, "unlink", original)
    assert store.cleanup_cache(selected, cache_root=cache.parent)["removed"] == 1
    assert store.list_chunks(selected)[0]["cache_path"] is None


def test_cleanup_never_removes_source_media_or_outside_paths(repository, tmp_path):
    _, source, store = source_and_store(repository)
    selected = lineage(store, source)
    chunk = store.list_chunks(selected)[0]
    media = tmp_path / "source.wav"
    media.write_bytes(b"raw original")
    store.db.execute("UPDATE sources SET stored_path = ? WHERE id = ?", (str(media), source["id"]))
    store.set_chunk_cache_path(chunk["id"], media)
    assert store.cleanup_cache(selected, cache_root=tmp_path)["rejected"] == 1
    assert media.read_bytes() == b"raw original"
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"outside")
    store.set_chunk_cache_path(chunk["id"], outside)
    assert store.cleanup_cache(selected, cache_root=tmp_path / "cache")["rejected"] == 1
    assert outside.exists()


def test_cleanup_holds_submission_transaction_through_deletion(repository, tmp_path, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from media_transcriber.services import longform_media

    session, source, store = source_and_store(repository)
    selected = lineage(store, source)
    chunk = store.list_chunks(selected)[0]
    cache = tmp_path / "chunk.wav"
    cache.write_bytes(b"cache")
    store.set_chunk_cache_path(chunk["id"], cache)
    entered, release, submitted, attempting = (threading.Event() for _ in range(4))
    original = longform_media.remove_cache_files
    def blocking(paths, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(paths, **kwargs)
    monkeypatch.setattr(longform_media, "remove_cache_files", blocking)
    def submit():
        attempting.set()
        result = repository.create_job(session_id=session["id"], source_id=source["id"],
                    job_type="transcribe", engine="demo", options={})
        submitted.set()
        return result
    with ThreadPoolExecutor(max_workers=2) as pool:
        cleaning = pool.submit(store.cleanup_cache, selected, cache_root=tmp_path)
        assert entered.wait(5)
        queued = pool.submit(submit)
        try:
            assert attempting.wait(5)
            assert not submitted.wait(.1)
            assert cache.exists()
        finally:
            release.set()
        assert cleaning.result()["removed"] == 1
        assert queued.result()["status"] == "queued"
    with pytest.raises(LongFormConflictError):
        store.cleanup_cache(selected, cache_root=tmp_path)


@pytest.mark.parametrize("format_name", ["txt", "md", "srt", "vtt", "json", "csv"])
def test_mixed_status_exports_include_every_source(repository, format_name):
    import json
    session, source, store = source_and_store(repository)
    first = lineage(store, source)
    accept(store, first)
    failed = store.claim_next_chunk(first)
    store.fail_chunk(failed["id"], error="synthetic failure", retryable=False)
    publish(store, first)
    unknown = repository.create_source(session_id=session["id"], kind="file", name="@unknown", duration_ms=None)
    silent = repository.create_source(session_id=session["id"], kind="file", name="silent", duration_ms=60_000)
    silent_lineage = lineage(store, silent)
    accept(store, silent_lineage, None); accept(store, silent_lineage, None); publish(store, silent_lineage)
    summary = store.session_completeness(session["id"])
    content, _, _ = render_export(format_name, session=session, segments=repository.list_segments(session["id"]),
                                 completeness=summary)
    assert source["id"] in content and unknown["id"] in content and silent["id"] in content
    if format_name == "json":
        parsed = json.loads(content)
        assert parsed["completeness"]["coverage"] is None
        assert not parsed["completeness"]["is_complete"]
    elif format_name == "csv":
        rows = list(csv.DictReader(io.StringIO(content)))
        statuses = [row for row in rows if row["record_type"] == "source_status"]
        assert len(statuses) == 3
        assert next(row for row in statuses if row["source_id"] == silent["id"])["complete"] == "True"
    else:
        assert "INCOMPLETE TRANSCRIPT" in content
        assert "coverage unknown" in content
        assert "failed 1" in content

def test_end_to_end_synthetic_restart_and_recovery(tmp_path):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "scripts/accept_longform.py"
    spec = importlib.util.spec_from_file_location("accept_longform", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.run_acceptance(tmp_path)["synthetic_end_to_end"] == "PASS"


def test_export_snapshot_excludes_concurrent_publication(client, monkeypatch):
    import threading
    app = client.app
    repository, store = app.state.repository, app.state.longform
    session, source, _ = source_and_store(repository)
    selected = lineage(store, source)
    accept(store, selected); publish(store, selected)
    original = repository.list_segments
    def during_read(*args, **kwargs):
        rows = original(*args, **kwargs)
        if kwargs.get("limit") == -1:
            def publish_more():
                accept(store, selected, "new snapshot text")
                publish(store, selected)
            thread = threading.Thread(target=publish_more)
            thread.start(); thread.join(5)
            assert not thread.is_alive()
        return rows
    monkeypatch.setattr(repository, "list_segments", during_read)
    response = client.get(f"/api/sessions/{session['id']}/export?format=json")
    assert response.status_code == 200
    snapshot = response.json()
    assert len(snapshot["segments"]) == 1
    assert snapshot["completeness"]["coverage"] == .5
    assert store.session_completeness(session["id"])["is_complete"] is True


def test_export_has_no_100000_row_cutoff(client):
    app = client.app
    session, source, _ = source_and_store(app.state.repository)
    with app.state.database.transaction() as connection:
        connection.execute(
            """WITH RECURSIVE n(x) AS (
                SELECT 0 UNION ALL SELECT x+1 FROM n WHERE x < 100000
            ) INSERT INTO transcript_segments(
                id, session_id, source_id, ordinal, capture_start_ms, capture_end_ms,
                source_start_ms, source_end_ms, text, created_at, updated_at
            ) SELECT 'large-' || x, ?, ?, x, x*10, x*10+1, x*10, x*10+1,
                CASE WHEN x = 100000 THEN 'final export marker' ELSE 'synthetic row' END,
                'now', 'now' FROM n""", (session["id"], source["id"]))
    response = client.get(f"/api/sessions/{session['id']}/export?format=txt")
    assert response.status_code == 200
    assert response.text.count("synthetic row") == 100000
    assert "final export marker" in response.text
    assert "INCOMPLETE TRANSCRIPT" in response.text


def test_retry_incompatible_media_does_not_mutate_chunks(client, tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("acceptance", Path(__file__).resolve().parents[1] / "scripts/accept_longform.py")
    acceptance = importlib.util.module_from_spec(spec); spec.loader.exec_module(acceptance)
    app = client.app
    session = app.state.repository.create_session("Exact retry identity")
    raw = tmp_path / "synthetic.wav"; raw.write_bytes(b"synthetic original")
    source = app.state.repository.create_source(session_id=session["id"], kind="file", name="raw",
                                                duration_ms=90_000, stored_path=raw)
    app.state.jobs.engines["demo"] = acceptance.SyntheticEngine(fail={1})
    failed = acceptance.terminal(client, acceptance.queue(client, source["id"]))
    assert failed["status"] == "failed"
    selected = failed["lineage_id"]
    before = app.state.longform.list_chunks(selected)
    raw.write_bytes(b"different synthetic source")
    retry = client.post(f"/api/transcription-lineages/{selected}/retry-failed")
    assert retry.status_code == 202
    rejected = acceptance.terminal(client, retry.json()["job"]["id"])
    assert rejected["status"] == "failed"
    assert "no longer matches" in rejected["error"]
    assert app.state.longform.list_chunks(selected) == before
    assert len(app.state.longform.list_lineages(source["id"])) == 1


def test_reprojection_keeps_segment_ids_for_open_editors(repository):
    session, source, store = source_and_store(repository)
    selected = lineage(store, source)
    accept(store, selected); publish(store, selected)
    row = repository.list_segments(session["id"])[0]
    # Repeated projection while the user is editing must keep the endpoint ID.
    publish(store, selected)
    assert repository.list_segments(session["id"])[0]["id"] == row["id"]


def test_running_zero_coverage_has_no_eta(client):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("acceptance_zero", Path(__file__).resolve().parents[1] / "scripts/accept_longform.py")
    acceptance = importlib.util.module_from_spec(spec); spec.loader.exec_module(acceptance)
    app = client.app
    session, source, _ = source_and_store(app.state.repository)
    engine = acceptance.SyntheticEngine(block=0)
    app.state.jobs.engines["demo"] = engine
    job_id = acceptance.queue(client, source["id"])
    assert engine.entered.wait(10)
    result = client.get(f"/api/jobs/{job_id}").json()["result"]
    assert result["coverage"] == 0
    assert result["completed_chunks"] == 0 and result["running_chunks"] == 1
    assert result["estimated_remaining_seconds"] is None
    assert result["capture_real_time_factor"] is None and result["source_real_time_factor"] is None
    client.post(f"/api/jobs/{job_id}/cancel")
    assert acceptance.terminal(client, job_id)["status"] == "cancelled"


def test_invalid_projection_diagnostic_does_not_claim_manual_authorization_would_fix_it(repository):
    session, source, store = source_and_store(repository)
    selected = lineage(store, source)
    chunk = accept(store, selected); publish(store, selected)
    row = repository.list_segments(session["id"])[0]
    repository.update_segment(row["id"], text="manual remains", speaker=None)
    projector = LongFormTranscriptProjector(store.db)
    with pytest.raises(ValueError):
        projector.project(selected, [{"chunk_id": chunk["id"], "text": ""}], model_id="demo", complete=False)
    assert projector.recovery_diagnostics()[0]["code"] == "projection_failed"
    assert repository.list_segments(session["id"])[0]["text"] == "manual remains"
