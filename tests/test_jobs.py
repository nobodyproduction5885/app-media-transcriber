from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path

from media_transcriber.config import Settings
from media_transcriber.database import Database
from media_transcriber.jobs import JobManager
from media_transcriber.repository import Repository


@dataclass
class BlockingEngine:
    started: threading.Event
    name: str = "blocking"

    def available(self):
        return True, "test engine"

    def transcribe(self, audio_path: Path, **kwargs):
        self.started.set()
        cancelled = kwargs["cancelled"]
        while not cancelled():
            time.sleep(0.01)
        raise InterruptedError("Transcription was cancelled")


def make_settings(tmp_path: Path) -> Settings:
    data = tmp_path / "workspace"
    return Settings(
        data_dir=data,
        database_path=data / "app.sqlite3",
        media_dir=data / "media",
        cache_dir=data / "cache",
        exports_dir=data / "exports",
        max_workers=1,
    )


def wait_for_status(repository: Repository, job_id: str, statuses: set[str]):
    deadline = time.time() + 5
    while time.time() < deadline:
        job = repository.get_job(job_id)
        if job["status"] in statuses:
            return job
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not reach {statuses}")


def test_job_manager_cancels_running_job_and_closes_worker_connection(tmp_path: Path):
    settings = make_settings(tmp_path)
    settings.ensure_directories()
    database = Database(settings.database_path)
    repository = Repository(database)
    session = repository.create_session("Jobs")
    source_path = settings.media_dir / "source.wav"
    source_path.write_bytes(b"RIFF" + b"\x00" * 40)
    source = repository.create_source(
        session_id=session["id"],
        kind="file",
        name="Demo source",
        duration_ms=1000,
        stored_path=source_path,
    )
    manager = JobManager(repository, settings)
    started = threading.Event()
    manager.engines["demo"] = BlockingEngine(started)
    try:
        job = manager.submit_transcription(
            source["id"],
            {
                "engine": "demo",
                "model": "test",
                "playback_rate": 1,
                "normalize_speed": False,
            },
        )
        assert started.wait(timeout=2)
        requested = manager.cancel(job["id"])
        assert requested["message"] == "Cancellation requested"
        terminal = wait_for_status(repository, job["id"], {"cancelled"})
        assert terminal["status"] == "cancelled"
        assert repository.get_source(source["id"])["status"] == "ready"
    finally:
        manager.shutdown()
        # The main test-thread connection may remain, but the worker connection is gone.
        assert database.open_connection_count <= 1
        database.close_all_connections()


def test_job_manager_recovers_interrupted_job(tmp_path: Path):
    settings = make_settings(tmp_path)
    settings.ensure_directories()
    database = Database(settings.database_path)
    repository = Repository(database)
    session = repository.create_session("Recovery")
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
    manager = JobManager(repository, settings)
    try:
        recovered = repository.get_job(job["id"])
        assert recovered["status"] == "failed"
        assert "restart" in recovered["message"]
        recovered_source = repository.get_source(source["id"])
        assert recovered_source["status"] == "error"
        assert recovered_source["metadata"]["last_job_interrupted"] == job["id"]
        assert any(item["name"] == "demo" for item in manager.engine_capabilities())
    finally:
        manager.shutdown()
        database.close_all_connections()


def test_shutdown_rejects_new_jobs(tmp_path: Path):
    settings = make_settings(tmp_path)
    settings.ensure_directories()
    database = Database(settings.database_path)
    repository = Repository(database)
    session = repository.create_session("Shutdown")
    source = repository.create_source(
        session_id=session["id"], kind="file", name="Source"
    )
    manager = JobManager(repository, settings)
    manager.shutdown()
    try:
        from media_transcriber.repository import ConflictError

        try:
            manager.submit_transcription(source["id"], {"engine": "demo"})
        except ConflictError as exc:
            assert "shutting down" in str(exc)
        else:
            raise AssertionError("Expected a shutdown conflict")
    finally:
        database.close_all_connections()
