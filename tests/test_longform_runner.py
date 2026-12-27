from __future__ import annotations

from pathlib import Path

import pytest

from media_transcriber.database import Database
from media_transcriber.engines.base import SegmentResult, TranscriptionResult, WordResult
from media_transcriber.longform import LongFormStore
from media_transcriber.longform_runner import LongFormRunner
from media_transcriber.repository import Repository


class FakeEngine:
    name = "fake"

    def __init__(self, *, fail_first: bool = False, cancellation=None):
        self.calls = 0
        self.fail_first = fail_first
        self.cancellation = cancellation

    def available(self):
        return True, "ready"

    def transcribe(self, audio_path, **kwargs):
        self.calls += 1
        if self.fail_first and self.calls == 1:
            raise RuntimeError("transient")
        if self.cancellation:
            self.cancellation["engine_calls"] = self.calls
        start = 0.0
        words = [
            WordResult("alpha", start, start + 500, 0.9),
            WordResult("boundary", start + 500, start + 1000, 0.9),
        ]
        return TranscriptionResult(
            segments=[
                SegmentResult(
                    start_ms=start,
                    end_ms=start + 1000,
                    text="alpha boundary",
                    language="en",
                    confidence=0.9,
                    words=words,
                )
            ],
            language="en",
            language_probability=0.99,
            model_id="fake-v1",
            duration_ms=1000,
        )


def make_store(tmp_path: Path):
    database = Database(tmp_path / "db.sqlite3")
    repository = Repository(database)
    session = repository.create_session("runner")
    source = repository.create_source(
        session_id=session["id"],
        kind="file",
        name="source",
        duration_ms=60_000,
    )
    store = LongFormStore(database)
    selection = store.create_or_resume_lineage(
        source_id=source["id"],
        source_fingerprint="source-hash",
        duration_ms=60_000,
        options={
            "engine": "fake",
            "model": "fake",
            "chunk_duration_seconds": 30,
            "chunk_overlap_seconds": 1,
            "max_chunk_attempts": 2,
        },
    )
    return database, store, selection.lineage["id"]


def fake_extract(_source, target, **_kwargs):
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"R" * 100)
    return target


def test_runner_completes_all_chunks_and_deletes_accepted_pcm(tmp_path: Path):
    database, store, lineage_id = make_store(tmp_path)
    prepared = tmp_path / "prepared.wav"
    prepared.write_bytes(b"P" * 100)
    runner = LongFormRunner(store, window_extractor=fake_extract)
    engine = FakeEngine()
    result = runner.run(
        lineage_id,
        engine=engine,
        prepared_audio=prepared,
        cache_root=tmp_path / "cache",
        options={"model": "fake"},
        playback_rate=1.0,
        speed_was_normalized=True,
    )
    assert result.cancelled is False
    assert result.lineage["status"] == "completed"
    assert result.lineage["coverage"] == 1.0
    assert engine.calls == 2
    assert all(item["cache_path"] is None for item in store.list_chunks(lineage_id))
    assert not list((tmp_path / "cache").rglob("*.wav"))
    database.close_thread_connection()


def test_runner_retries_transient_chunk_failure(tmp_path: Path):
    database, store, lineage_id = make_store(tmp_path)
    prepared = tmp_path / "prepared.wav"
    prepared.write_bytes(b"P" * 100)
    runner = LongFormRunner(store, window_extractor=fake_extract)
    engine = FakeEngine(fail_first=True)
    result = runner.run(
        lineage_id,
        engine=engine,
        prepared_audio=prepared,
        cache_root=tmp_path / "cache",
        options={"model": "fake"},
        playback_rate=1.0,
        speed_was_normalized=True,
    )
    assert result.lineage["status"] == "completed"
    assert engine.calls == 3
    assert store.list_chunks(lineage_id)[0]["attempts"] == 2
    database.close_thread_connection()


def test_runner_cancellation_preserves_completed_coverage(tmp_path: Path):
    database, store, lineage_id = make_store(tmp_path)
    prepared = tmp_path / "prepared.wav"
    prepared.write_bytes(b"P" * 100)
    state = {"engine_calls": 0}
    engine = FakeEngine(cancellation=state)
    runner = LongFormRunner(store, window_extractor=fake_extract)

    def cancelled():
        return state["engine_calls"] >= 1

    result = runner.run(
        lineage_id,
        engine=engine,
        prepared_audio=prepared,
        cache_root=tmp_path / "cache",
        options={"model": "fake"},
        playback_rate=1.0,
        speed_was_normalized=True,
        cancelled=cancelled,
    )
    assert result.cancelled is True
    assert result.lineage["completed_chunks"] == 1
    assert result.lineage["coverage"] == 0.5
    assert result.lineage["status"] == "partial"
    database.close_thread_connection()


@pytest.mark.parametrize(
    ("normalized", "expected"),
    [
        (True, (10_000.0, 20_000.0)),
        (False, (10_000.0, 20_000.0)),
    ],
)
def test_dual_clock_mapping_for_two_x(normalized, expected):
    capture, source = LongFormRunner._map_local_time(
        10_000,
        decode_source_start=0,
        decode_capture_start=0,
        playback_rate=2.0,
        speed_was_normalized=normalized,
    )
    if normalized:
        assert (capture, source) == (5_000.0, 10_000.0)
    else:
        assert (capture, source) == expected


def test_unavailable_engine_fails_before_claim(tmp_path: Path):
    database, store, lineage_id = make_store(tmp_path)
    prepared = tmp_path / "prepared.wav"
    prepared.write_bytes(b"P" * 100)

    class Unavailable(FakeEngine):
        def available(self):
            return False, "missing runtime"

    with pytest.raises(RuntimeError, match="missing runtime"):
        LongFormRunner(store, window_extractor=fake_extract).run(
            lineage_id,
            engine=Unavailable(),
            prepared_audio=prepared,
            cache_root=tmp_path / "cache",
            options={},
            playback_rate=1,
            speed_was_normalized=True,
        )
    assert store.get_lineage(lineage_id)["pending_chunks"] == 2
    database.close_thread_connection()


def test_cleanup_failure_cannot_reverse_accepted_chunk(tmp_path: Path, monkeypatch):
    database, store, lineage_id = make_store(tmp_path)
    prepared = tmp_path / "prepared.wav"
    prepared.write_bytes(b"P" * 100)
    runner = LongFormRunner(store, window_extractor=fake_extract)
    original_unlink = Path.unlink

    def guarded_unlink(self, *args, **kwargs):
        if self.name.startswith("chunk-"):
            raise PermissionError("locked")
        return original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", guarded_unlink)
    result = runner.run(
        lineage_id,
        engine=FakeEngine(),
        prepared_audio=prepared,
        cache_root=tmp_path / "cache",
        options={"model": "fake"},
        playback_rate=1.0,
        speed_was_normalized=True,
    )
    assert result.lineage["status"] == "completed"
    assert result.lineage["completed_chunks"] == 2
    assert all(item["status"] == "completed" for item in store.list_chunks(lineage_id))
    database.close_thread_connection()


def test_progress_callback_failure_cannot_reverse_acceptance(tmp_path: Path):
    database, store, lineage_id = make_store(tmp_path)
    prepared = tmp_path / "prepared.wav"
    prepared.write_bytes(b"P" * 100)

    def broken_progress(_progress, message):
        if message == "Accepted transcription chunk":
            raise RuntimeError("presentation failed")

    result = LongFormRunner(store, window_extractor=fake_extract).run(
        lineage_id,
        engine=FakeEngine(),
        prepared_audio=prepared,
        cache_root=tmp_path / "cache",
        options={"model": "fake"},
        playback_rate=1.0,
        speed_was_normalized=True,
      progress=broken_progress,
    )
    assert result.lineage["status"] == "completed"
    database.close_thread_connection()


def test_engine_receives_capture_window_duration_when_speed_not_normalized(tmp_path: Path):
    database, store, lineage_id = make_store(tmp_path)
    prepared = tmp_path / "prepared.wav"
    prepared.write_bytes(b"P" * 100)
    durations = []

    class DurationEngine(FakeEngine):
        def transcribe(self, audio_path, **kwargs):
            durations.append(kwargs["duration_ms"])
            return super().transcribe(audio_path, **kwargs)

    LongFormRunner(store, window_extractor=fake_extract).run(
        lineage_id,
        engine=DurationEngine(),
        prepared_audio=prepared,
        cache_root=tmp_path / "cache",
        options={"model": "fake"},
        playback_rate=2.0,
        speed_was_normalized=False,
    )
    assert durations == [15_500, 15_500]
    database.close_thread_connection()
