from __future__ import annotations

import json
import mimetypes
import os
import re
import shutil
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import __version__
from .config import Settings
from .database import Database, new_id
from .jobs import JobManager
from .longform import LongFormConflictError, LongFormNotFoundError, LongFormStore
from .longform_projection import LongFormTranscriptProjector
from .models import (
    CaptureStartRequest,
    CreateSessionRequest,
    HealthResponse,
    TranscribeRequest,
    UpdateSegmentRequest,
    UpdateSessionRequest,
)
from .repository import ConflictError, NotFoundError, Repository
from .services.capture import CaptureError, CaptureManager
from .services.exports import render_export
from .services.media import (
    MediaError,
    extract_channel,
    ffprobe,
    safe_filename,
    waveform_peaks,
)


def create_app(settings: Settings | None = None, *, seed_demo: bool = True) -> FastAPI:
    settings = settings or Settings.load()
    if settings.host not in {"127.0.0.1", "localhost", "::1", "[::1]"}:
        raise ValueError("Media Transcriber Workbench currently supports loopback-only serving")
    settings.ensure_directories()
    database = Database(settings.database_path)
    jobs: JobManager | None = None
    try:
        repository = Repository(database)
        repository.recover_orphaned_captures()
        longform = LongFormStore(database)
        projector = LongFormTranscriptProjector(database)
        longform.recover_interrupted()
        projection_recovery = projector.rebuild_authoritative(longform)
        jobs = JobManager(repository, settings, longform=longform, projector=projector)
        capture = CaptureManager(settings)
        if seed_demo:
            repository.ensure_demo_session()
    except Exception:
        if jobs is not None:
            jobs.shutdown()
        database.close_all_connections()
        raise

    def finalize_capture(source_id: str) -> dict[str, Any]:
        source = repository.get_source(source_id)
        active = capture.get_capture(source_id)
        try:
            output_path = capture.stop(source_id)
            metadata = ffprobe(output_path, settings.ffprobe_path)
            return repository.update_source(
                source_id,
                status="ready",
                duration_ms=metadata["duration_ms"],
                sample_rate=metadata["sample_rate"],
                channels=metadata["channels"],
                codec=metadata["codec"],
                metadata={
                    **source.get("metadata", {}),
                    "format": metadata["format"],
                    "size": metadata["size"],
                    "capture_diagnostics": active.diagnostics if active else {},
                    "capture_elapsed_seconds": (active.stop_requested_monotonic - active.started_monotonic)
                    if active and active.stop_requested_monotonic is not None else None,
                },
            )
        except (CaptureError, MediaError):
            repository.update_source(source_id, status="error")
            raise

    monitor_stop = threading.Event()

    def monitor_captures() -> None:
        try:
            while not monitor_stop.wait(0.25):
                capture.reconcile_failures(lambda source_id: repository.update_source(source_id, status="error"))
        finally:
            database.close_thread_connection()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        monitor = threading.Thread(target=monitor_captures, name="capture-monitor")
        monitor.start()
        try:
            yield
        finally:
            capture.begin_shutdown()
            monitor_stop.set()
            monitor.join()

            for active_capture in list(capture.active()):
                source_id = active_capture["id"]
                try:
                    finalize_capture(source_id)
                except Exception:
                    try:
                        repository.update_source(source_id, status="error")
                    except Exception:
                        pass
            try:
                capture.close()
            finally:
                jobs.shutdown()
                database.close_all_connections()

    app = FastAPI(
        title="Media Transcriber Workbench",
        version=__version__,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.database = database
    app.state.repository = repository
    app.state.jobs = jobs
    app.state.capture = capture
    app.state.longform = longform
    app.state.longform_projector = projector
    app.state.longform_projection_recovery = projection_recovery
    allowed_hosts = ["127.0.0.1", "localhost", "testserver", "[::1]", "::1"]
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)

    static_dir = Path(__file__).with_name("static")
    app.mount("/assets", StaticFiles(directory=static_dir), name="assets")

    @app.exception_handler(NotFoundError)
    async def handle_not_found(_, exc: NotFoundError):
        return Response(
            content=json.dumps({"detail": str(exc)}),
            status_code=404,
            media_type="application/json",
        )

    @app.exception_handler(ConflictError)
    async def handle_conflict(_, exc: ConflictError):
        return Response(
            content=json.dumps({"detail": str(exc)}),
            status_code=409,
            media_type="application/json",
        )

    @app.exception_handler(LongFormConflictError)
    async def handle_longform_conflict(_, exc: LongFormConflictError):
        return Response(content=json.dumps({"detail": str(exc)}), status_code=409, media_type="application/json")

    @app.exception_handler(LongFormNotFoundError)
    async def handle_longform_not_found(_, exc: LongFormNotFoundError):
        return Response(content=json.dumps({"detail": str(exc)}), status_code=404, media_type="application/json")

    @app.exception_handler(MediaError)
    async def handle_media_error(_, exc: MediaError):
        return Response(
            content=json.dumps({"detail": str(exc)}),
            status_code=422,
            media_type="application/json",
        )

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse((static_dir / "index.html").read_text(encoding="utf-8"))

    @app.get("/favicon.svg")
    def favicon() -> FileResponse:
        return FileResponse(static_dir / "favicon.svg", media_type="image/svg+xml")

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "capabilities": settings.capabilities(),
        }

    @app.get("/api/capabilities")
    def capabilities() -> dict[str, Any]:
        return {
            **settings.capabilities(),
            "engines": jobs.engine_capabilities(),
            "capture": capture.capabilities(),
            "export_formats": ["txt", "md", "json", "srt", "vtt", "csv"],
            "source_kinds": [
                "file",
                "application",
                "device_input",
                "device_output",
                "system_mix",
                "derived_channel",
            ],
        }

    @app.get("/api/sessions")
    def list_sessions() -> list[dict[str, Any]]:
        return repository.list_sessions()

    @app.post("/api/sessions", status_code=201)
    def create_session(payload: CreateSessionRequest) -> dict[str, Any]:
        return repository.create_session(payload.title)

    @app.get("/api/sessions/{session_id}")
    def get_session(session_id: str) -> dict[str, Any]:
        return repository.get_session(session_id)

    @app.patch("/api/sessions/{session_id}")
    def update_session(
        session_id: str, payload: UpdateSessionRequest
    ) -> dict[str, Any]:
        return repository.update_session(session_id, payload.title)

    @app.delete("/api/sessions/{session_id}", status_code=204)
    def delete_session(session_id: str) -> Response:
        session = repository.get_session(session_id)
        active_ids = {item["id"] for item in capture.active()}
        if any(source["id"] in active_ids for source in session.get("sources", [])):
            raise HTTPException(
                status_code=409,
                detail="Stop every active capture in this session before deleting it",
            )
        sources = repository.delete_session(session_id)
        for source in sources:
            _remove_source_artifacts(source, settings)
        session_media = settings.media_dir / session_id
        if _is_inside(session_media, settings.media_dir):
            shutil.rmtree(session_media, ignore_errors=True)
        return Response(status_code=204)

    @app.post("/api/sessions/{session_id}/sources/upload", status_code=201)
    async def upload_source(
        session_id: str,
        file: UploadFile = File(...),
        playback_rate: float = Query(default=1.0, ge=0.25, le=8.0),
    ) -> dict[str, Any]:
        repository.get_session(session_id)
        original_name = file.filename or "media"
        safe_name = safe_filename(original_name)
        display_name = Path(original_name).stem.strip() or Path(safe_name).stem or "media"
        upload_key = new_id()
        target_dir = settings.media_dir / session_id
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / f"{upload_key}-{safe_name}"
        temporary = target_path.with_suffix(target_path.suffix + ".part")
        total = 0
        try:
            with temporary.open("wb") as stream:
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > settings.max_upload_bytes:
                        raise HTTPException(status_code=413, detail="Uploaded media exceeds the configured limit")
                    stream.write(chunk)
            os.replace(temporary, target_path)
            metadata = await run_in_threadpool(ffprobe, target_path, settings.ffprobe_path)
            if not metadata["has_audio"]:
                raise HTTPException(status_code=422, detail="The imported media has no readable audio stream")
            source = repository.create_source(
                session_id=session_id,
                kind="file",
                name=display_name[:160],
                stored_path=target_path,
                original_name=original_name,
                mime_type=file.content_type or mimetypes.guess_type(original_name)[0],
                duration_ms=metadata["duration_ms"],
                sample_rate=metadata["sample_rate"],
                channels=metadata["channels"],
                codec=metadata["codec"],
                playback_rate=playback_rate,
                metadata={
                    "has_video": metadata["has_video"],
                    "format": metadata["format"],
                    "size": metadata["size"],
                    "bit_rate": metadata["bit_rate"],
                    "video": metadata["video"],
                },
            )
            return source
        except Exception:
            temporary.unlink(missing_ok=True)
            if target_path.exists() and not any(
                source.get("stored_path") == str(target_path)
                for source in repository.list_sources(session_id)
            ):
                target_path.unlink(missing_ok=True)
            raise
        finally:
            await file.close()

    @app.get("/api/sessions/{session_id}/sources")
    def list_sources(session_id: str) -> list[dict[str, Any]]:
        repository.get_session(session_id)
        return repository.list_sources(session_id)

    @app.get("/api/sources/{source_id}")
    def get_source(source_id: str) -> dict[str, Any]:
        return repository.get_source(source_id)

    @app.delete("/api/sources/{source_id}", status_code=204)
    def delete_source(source_id: str) -> Response:
        source_tree = repository.get_source_tree(source_id)
        active_ids = {item["id"] for item in capture.active()}
        if any(source["id"] in active_ids for source in source_tree):
            raise HTTPException(
                status_code=409,
                detail="Stop every active capture in this source tree before deleting it",
            )
        deleted = repository.delete_source_tree(source_id)
        for source in deleted:
            _remove_source_artifacts(source, settings)
        channel_dir = settings.media_dir / source_tree[0]["session_id"] / f"{source_id}-channels"
        if _is_inside(channel_dir, settings.media_dir):
            shutil.rmtree(channel_dir, ignore_errors=True)
        return Response(status_code=204)

    @app.get("/api/sources/{source_id}/media")
    def stream_source(source_id: str) -> FileResponse:
        source = repository.get_source(source_id)
        raw_path = source.get("stored_path")
        path = Path(raw_path) if raw_path else None
        if not path or not path.exists() or not _is_inside(path, settings.media_dir):
            raise HTTPException(status_code=404, detail="Source media is unavailable")
        return FileResponse(
            path,
            filename=source.get("original_name") or source["name"],
            media_type=source.get("mime_type") or "application/octet-stream",
        )

    @app.get("/api/sources/{source_id}/peaks")
    def source_peaks(
        source_id: str, points: int = Query(default=640, ge=32, le=4000)
    ) -> dict[str, Any]:
        source = repository.get_source(source_id)
        raw_path = source.get("stored_path")
        peak_path = Path(raw_path) if raw_path else None
        if not peak_path or not peak_path.exists() or not _is_inside(peak_path, settings.media_dir):
            # Deterministic visual seed for the built-in demo.
            values = [
                round(0.16 + 0.65 * abs(__import__("math").sin(index * 0.21)) * (0.65 + 0.35 * abs(__import__("math").sin(index * 0.041))), 4)
                for index in range(points)
            ]
        else:
            values = waveform_peaks(
                peak_path,
                ffmpeg_path=settings.ffmpeg_path,
                points=points,
                duration_ms=source.get("duration_ms"),
            )
        return {"source_id": source_id, "points": values, "preview": len(values) == points}

    @app.post("/api/sources/{source_id}/split-channels", status_code=201)
    def split_source_channels(source_id: str) -> dict[str, Any]:
        source = repository.get_source(source_id)
        raw_path = source.get("stored_path")
        source_path = Path(raw_path) if raw_path else None
        if (
            not source_path
            or not source_path.exists()
            or not _is_inside(source_path, settings.media_dir)
        ):
            raise HTTPException(status_code=422, detail="The source media file is unavailable")
        channels = int(source.get("channels") or 0)
        if channels < 2:
            raise HTTPException(status_code=422, detail="The selected source is not multichannel")
        if channels > 32:
            raise HTTPException(
                status_code=422,
                detail="Automatic splitting is limited to 32 physical channels per source",
            )

        existing = {
            int(item.get("metadata", {}).get("channel_index")): item
            for item in repository.list_sources(source["session_id"])
            if item.get("kind") == "derived_channel"
            and item.get("metadata", {}).get("parent_source_id") == source_id
            and isinstance(item.get("metadata", {}).get("channel_index"), int)
        }
        output_dir = settings.media_dir / source["session_id"] / f"{source_id}-channels"
        output_dir.mkdir(parents=True, exist_ok=True)
        created_ids: list[str] = []
        results: list[dict[str, Any]] = []
        labels = ["Left", "Right"] if channels == 2 else []
        try:
            for index in range(channels):
                prior = existing.get(index)
                prior_path = Path(prior["stored_path"]) if prior and prior.get("stored_path") else None
                if (
                    prior
                    and prior_path
                    and prior_path.exists()
                    and _is_inside(prior_path, settings.media_dir)
                ):
                    results.append(repository.get_source(prior["id"]))
                    continue
                target = output_dir / f"channel-{index + 1:02d}.wav"
                extract_channel(
                    source_path,
                    target,
                    channel_index=index,
                    ffmpeg_path=settings.ffmpeg_path,
                )
                metadata = ffprobe(target, settings.ffprobe_path)
                label = labels[index] if labels else f"Channel {index + 1}"
                child = repository.create_source(
                    session_id=source["session_id"],
                    kind="derived_channel",
                    name=f"{source['name']} · {label}",
                    stored_path=target,
                    original_name=target.name,
                    mime_type="audio/wav",
                    duration_ms=metadata["duration_ms"],
                    sample_rate=metadata["sample_rate"],
                    channels=metadata["channels"],
                    codec=metadata["codec"],
                    playback_rate=float(source.get("playback_rate") or 1.0),
                    metadata={
                        "parent_source_id": source_id,
                        "parent_source_name": source["name"],
                        "channel_index": index,
                        "channel_number": index + 1,
                        "channel_count": channels,
                        "channel_label": label,
                        "derived_operation": "physical_channel_split",
                        "format": metadata["format"],
                        "size": metadata["size"],
                    },
                )
                created_ids.append(child["id"])
                results.append(child)
        except Exception:
            for created_id in created_ids:
                try:
                    created = repository.delete_source(created_id)
                    if created.get("stored_path"):
                        Path(created["stored_path"]).unlink(missing_ok=True)
                except Exception:
                    pass
            raise
        return {
            "source_id": source_id,
            "channel_count": channels,
            "created_count": len(created_ids),
            "sources": results,
        }

    @app.post("/api/sources/{source_id}/transcribe", status_code=202)
    def transcribe_source(
        source_id: str, payload: TranscribeRequest
    ) -> dict[str, Any]:
        source = repository.get_source(source_id)
        if payload.diarize:
            raise HTTPException(
                status_code=422,
                detail="Speaker diarization is not implemented in the executable pipeline",
            )
        options = payload.model_dump(mode="json")
        if "playback_rate" not in payload.model_fields_set:
            options["playback_rate"] = source.get("playback_rate") or 1.0
        try:
            return jobs.submit_transcription(source_id, options)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/jobs")
    def list_jobs(
        session_id: str | None = None,
        limit: int = Query(default=100, ge=1, le=500),
    ) -> list[dict[str, Any]]:
        return repository.list_jobs(session_id=session_id, limit=limit)

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        return repository.get_job(job_id)

    @app.get("/api/sources/{source_id}/transcription-lineages")
    def list_transcription_lineages(source_id: str) -> list[dict[str, Any]]:
        return longform.list_lineages(source_id)

    @app.get("/api/transcription-lineages/{lineage_id}")
    def get_transcription_lineage(lineage_id: str) -> dict[str, Any]:
        return longform.get_lineage(lineage_id)

    @app.get("/api/transcription-lineages/{lineage_id}/chunks")
    def list_transcription_chunks(lineage_id: str) -> list[dict[str, Any]]:
        return longform.list_chunks(lineage_id)

    @app.post("/api/transcription-lineages/{lineage_id}/retry-failed", status_code=202)
    def retry_failed_lineage(lineage_id: str) -> dict[str, Any]:
        return jobs.retry_lineage(lineage_id)

    @app.post("/api/transcription-lineages/{lineage_id}/cleanup-cache")
    def cleanup_lineage_cache(lineage_id: str) -> dict[str, Any]:
        return longform.cleanup_cache(lineage_id, cache_root=settings.cache_dir)

    @app.get("/api/transcription-recovery")
    def transcription_recovery(source_id: str | None = None) -> list[dict[str, Any]]:
        return projector.recovery_diagnostics(source_id)

    @app.get("/api/sources/{source_id}/overwrite-decision")
    def overwrite_decision(source_id: str) -> dict[str, Any]:
        repository.get_source(source_id)
        decision = projector.overwrite_decision(source_id)
        decision.pop("approved_manual")
        return decision

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        return jobs.cancel(job_id)

    @app.get("/api/sessions/{session_id}/transcript")
    def transcript(
        session_id: str,
        source_id: str | None = None,
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=500, ge=1, le=5000),
    ) -> dict[str, Any]:
        with database.snapshot():
            repository.get_session(session_id)
            completeness = longform.session_completeness(session_id, source_id=source_id)
            return {
                "segments": repository.list_segments(
                    session_id, source_id=source_id, offset=offset, limit=limit
                ),
                "offset": offset,
                "limit": limit,
                "completeness": completeness,
            }

    @app.patch("/api/segments/{segment_id}")
    def update_segment(
        segment_id: str, payload: UpdateSegmentRequest
    ) -> dict[str, Any]:
        return repository.update_segment(
            segment_id, text=payload.text, speaker=payload.speaker
        )

    @app.get("/api/sessions/{session_id}/search")
    def search_transcript(
        session_id: str, q: str = Query(min_length=1, max_length=500)
    ) -> dict[str, Any]:
        with database.snapshot():
            repository.get_session(session_id)
            return {
                "query": q,
                "results": repository.search_segments(session_id, q),
                "completeness": longform.session_completeness(session_id),
            }

    @app.get("/api/sessions/{session_id}/export")
    def export_transcript(
        session_id: str,
        format: str = Query(default="md", pattern="^(txt|md|markdown|json|srt|vtt|csv)$"),
    ) -> Response:
        with database.snapshot():
            session = repository.get_session(session_id)
            # SQLite LIMIT -1 means all rows; export must never silently truncate.
            segments = repository.list_segments(session_id, limit=-1)
            completeness = longform.session_completeness(session_id)
        content, media_type, extension = render_export(
            format, session=session, segments=segments, completeness=completeness
        )
        slug = re.sub(r"[^A-Za-z0-9_-]+", "-", session["title"]).strip("-")[:80] or "transcript"
        return Response(
            content=content,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{slug}.{extension}"'},
        )

    @app.get("/api/capture/processes")
    def capture_processes() -> dict[str, Any]:
        return {
            "capabilities": capture.capabilities(),
            "processes": capture.list_processes(),
            "active": capture.active(),
        }

    @app.get("/api/capture/devices")
    def capture_devices() -> dict[str, Any]:
        return {
            "capabilities": capture.capabilities(),
            "devices": capture.list_devices(),
            "active": capture.active(),
        }

    @app.post("/api/capture/start", status_code=201)
    def start_capture(payload: CaptureStartRequest) -> dict[str, Any]:
        repository.get_session(payload.session_id)
        mode = payload.mode.value
        if mode == "application" and payload.process_id is None:
            raise HTTPException(status_code=422, detail="process_id is required for application capture")
        if mode == "application" and not payload.include_process_tree:
            raise HTTPException(
                status_code=422,
                detail="The current process-loopback backend captures process trees only",
            )
        if mode in {"device_input", "device_output"} and not payload.device_id:
            raise HTTPException(status_code=422, detail="device_id is required for the selected device capture mode")
        target_dir = settings.media_dir / payload.session_id
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / f"capture-{new_id()}.wav"
        source = repository.create_source(
            session_id=payload.session_id,
            kind=mode,
            name=payload.name,
            stored_path=target_path,
            original_name=target_path.name,
            mime_type="audio/wav",
            process_id=payload.process_id,
            device_id=payload.device_id,
            playback_rate=payload.playback_rate,
            status="capturing",
            metadata={
                "include_process_tree": payload.include_process_tree,
                "exclude_process": payload.exclude_process,
                "capture_backend": "gstreamer-wasapi2src",
                "native_channels_preserved": True,
            },
        )
        try:
            if mode == "application":
                active = capture.start_process_capture(
                    capture_id=source["id"],
                    process_id=int(payload.process_id),
                    output_path=target_path,
                    exclude_process=payload.exclude_process,
                )
            else:
                active = capture.start_device_capture(
                    capture_id=source["id"],
                    output_path=target_path,
                    device_id=payload.device_id,
                    loopback=mode in {"device_output", "system_mix"},
                    source_mode=mode,
                )
        except Exception as exc:
            # Keep the durable source as an error if any media was written or
            # the capture manager still owns a worker. An untracked worker
            # must not outlive its provenance row or bypass deletion guards.
            # Unexpected backend exceptions also need a terminal source state.
            repository.update_source(source["id"], status="error")
            if not target_path.exists() and capture.get_capture(source["id"]) is None:
                repository.delete_source(source["id"])
            if isinstance(exc, CaptureError):
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            raise
        source["capture"] = {
            "pid": active.process.pid,
            "command": active.command,
            "source_mode": active.source_mode,
        }
        return source

    @app.post("/api/capture/{source_id}/stop")
    def stop_capture(source_id: str) -> dict[str, Any]:
        try:
            return finalize_capture(source_id)
        except (CaptureError, MediaError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app


def _is_inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _remove_source_artifacts(source: dict[str, Any], settings: Settings) -> None:
    raw_path = source.get("stored_path")
    if raw_path:
        path = Path(raw_path)
        if _is_inside(path, settings.media_dir):
            path.unlink(missing_ok=True)
    cache_dir = settings.cache_dir / source["id"]
    if _is_inside(cache_dir, settings.cache_dir):
        shutil.rmtree(cache_dir, ignore_errors=True)


def create_default_app() -> FastAPI:
    """Uvicorn factory with no import-time workspace or database side effects."""
    return create_app(
        Settings.load(),
        seed_demo=os.getenv("MEDIA_TRANSCRIBER_NO_DEMO") != "1",
    )
