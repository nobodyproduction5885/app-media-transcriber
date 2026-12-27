from __future__ import annotations

import threading
import time
import traceback
import hashlib
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .config import Settings
from .engines import engine_registry
from .repository import ConflictError, Repository
from .longform import LongFormConflictError, LongFormStore
from .longform_base import require_authoritative
from .chunking import pipeline_fingerprint
from .longform_projection import LongFormTranscriptProjector
from .longform_runner import LongFormRunner
from .services.clockmap import normalize_engine_segment
from .services.media import extract_audio
from .services.longform_media import PreparedAudio, prepare_audio_cached, stream_sha256, extract_audio_window
from .services.durations import resolve_source_durations


class JobManager:
    def __init__(
        self, repository: Repository, settings: Settings, *,
        longform: LongFormStore | None = None,
        projector: LongFormTranscriptProjector | None = None,
    ):
        self.repository = repository
        self.settings = settings
        self.engines = engine_registry()
        self.longform = longform or LongFormStore(repository.db)
        self.projector = projector or LongFormTranscriptProjector(repository.db)
        self.executor = ThreadPoolExecutor(
            max_workers=settings.max_workers,
            thread_name_prefix="media-transcriber",
        )
        self._futures: dict[str, Future[Any]] = {}
        self._cancellations: dict[str, threading.Event] = {}
        self._lock = threading.RLock()
        self._shutdown = False
        self._recover_interrupted_jobs()

    def _recover_interrupted_jobs(self) -> None:
        for job in self.repository.list_active_jobs():
            if job["status"] in {"queued", "running"}:
                self.repository.update_job(
                    job["id"],
                    status="failed",
                    progress=job["progress"],
                    message="Interrupted by application restart",
                    error="The previous process exited before this job reached a terminal state.",
                    result={**job.get("result", {}), "estimated_remaining_seconds": None,
                            "eta_basis": "interrupted"},
                    finished=True,
                )
                if job.get("source_id"):
                    try:
                        source = self.repository.get_source(job["source_id"])
                        self.repository.update_source(
                            job["source_id"],
                            status="error",
                            metadata={
                                **source.get("metadata", {}),
                                "last_job_interrupted": job["id"],
                            },
                        )
                    except Exception:
                        pass

    def engine_capabilities(self) -> list[dict[str, Any]]:
        result = []
        for name, engine in self.engines.items():
            available, detail = engine.available()
            result.append({"name": name, "available": available, "detail": detail})
        return result

    def submit_transcription(
        self, source_id: str, options: dict[str, Any], *, lineage_id: str | None = None
    ) -> dict[str, Any]:
        source = self.repository.get_source(source_id)
        if source.get("status") == "capturing":
            raise ConflictError("Stop the active capture before transcribing this source")
        engine_name = str(options.get("engine", "demo"))
        if engine_name not in self.engines:
            raise ValueError(f"Unknown transcription engine: {engine_name}")

        with self._lock:
            if self._shutdown:
                raise ConflictError("The transcription worker is shutting down")
            options = dict(options)
            options.setdefault("playback_rate", source.get("playback_rate") or 1.0)
            resolve_source_durations(source, playback_rate=float(options["playback_rate"]))
            approved_manual: dict[str, str] = {}
            with self.repository.db.transaction() as connection:
                if lineage_id:
                    lineage = self.longform._require_lineage(connection, lineage_id)
                    require_authoritative(connection, lineage)
                    if lineage["source_id"] != source_id:
                        raise LongFormConflictError("Requested lineage belongs to a different source")
                if options.get("allow_manual_overwrite"):
                    decision = self.projector.overwrite_decision(source_id)
                    if options.get("overwrite_revision") != decision["revision"]:
                        raise LongFormConflictError("Manual corrections changed; request a new overwrite decision")
                    approved_manual = decision["approved_manual"]
                job = self.repository.create_job(
                    session_id=source["session_id"], source_id=source_id,
                    job_type="transcribe", engine=engine_name, options=options,
                )
                if lineage_id:
                    self.longform.attach_job(job["id"], lineage_id)
            cancellation = threading.Event()
            try:
                future = self.executor.submit(
                    self._run_longform_transcription,
                    job["id"],
                    source_id,
                    options,
                    cancellation,
                    lineage_id,
                    approved_manual,
                )
            except RuntimeError as exc:
                self.repository.update_job(
                    job["id"],
                    status="failed",
                    message="Could not queue transcription",
                    error=str(exc),
                    finished=True,
                )
                raise ConflictError("The transcription worker is unavailable") from exc
            self._futures[job["id"]] = future
            self._cancellations[job["id"]] = cancellation
            future.add_done_callback(lambda _: self._cleanup(job["id"]))
        return job

    def retry_lineage(self, lineage_id: str) -> dict[str, Any]:
        lineage = self.longform.get_lineage(lineage_id)
        options = dict(lineage["options"])
        options.update(resume=True, force_new_lineage=False, retry_failed=True,
                       allow_manual_overwrite=False)
        job = self.submit_transcription(lineage["source_id"], options, lineage_id=lineage_id)
        return {"lineage": self.longform.get_lineage(lineage_id), "job": job}

    def cancel(self, job_id: str) -> dict[str, Any]:
        job = self.repository.get_job(job_id)
        if job["status"] in {"completed", "failed", "cancelled"}:
            return job
        with self._lock:
            event = self._cancellations.get(job_id)
            future = self._futures.get(job_id)
        if event:
            event.set()
        if future and future.cancel():
            return self.repository.update_job(
                job_id,
                status="cancelled",
                message="Cancelled before starting",
                progress=job["progress"],
                error=None,
                finished=True,
            )
        return self.repository.update_job(
            job_id,
            message="Cancellation requested",
        )

    def shutdown(self) -> None:
        """Cooperatively cancel work, reap workers, and reject new submissions."""
        with self._lock:
            if self._shutdown:
                return
            self._shutdown = True
            work = [
                (job_id, self._futures[job_id], self._cancellations[job_id])
                for job_id in list(self._futures)
                if job_id in self._cancellations
            ]

        for job_id, future, cancellation in work:
            cancellation.set()
            if future.cancel():
                try:
                    job = self.repository.get_job(job_id)
                    if job["status"] not in {"completed", "failed", "cancelled"}:
                        self.repository.update_job(
                            job_id,
                            status="cancelled",
                            message="Cancelled during application shutdown",
                            error=None,
                            finished=True,
                        )
                except Exception:
                    pass

        # Waiting is intentional: database connections and workspace files must
        # remain available until every worker reaches a terminal state.
        self.executor.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            self._futures.clear()
            self._cancellations.clear()

    def _cleanup(self, job_id: str) -> None:
        with self._lock:
            self._futures.pop(job_id, None)
            self._cancellations.pop(job_id, None)

    def _run_longform_transcription(
        self, job_id: str, source_id: str, options: dict[str, Any], cancellation: threading.Event,
        requested_lineage_id: str | None = None, approved_manual: dict[str, str] | None = None,
    ) -> None:
        """Run exactly one lineage; recognition and publication have distinct evidence."""
        started = time.perf_counter()
        lineage_id = None
        baseline_ms = 0
        playback_rate = float(options["playback_rate"])
        approved = dict(approved_manual or {})
        prepared = None

        def evidence(terminal: str | None = None) -> dict[str, Any]:
            if lineage_id is None:
                return {"elapsed_seconds": time.perf_counter() - started,
                        "estimated_remaining_seconds": None}
            current = self.longform.get_lineage(lineage_id)
            elapsed = max(0.0, time.perf_counter() - started)
            total_ms = current["source_duration_ms"]
            new_ms = max(0, current["completed_ms"] - baseline_ms)
            remaining = max(0, total_ms - current["completed_ms"])
            source_rtf = elapsed / (new_ms / 1000) if new_ms else None
            eta = (elapsed * remaining / new_ms) if new_ms and terminal is None else None
            complete = bool(current["publication_complete"] and current["publication_status"] == "published")
            if terminal == "completed" and complete:
                eta = 0.0
            result = {key: current[key] for key in (
                "total_chunks", "completed_chunks", "pending_chunks", "running_chunks",
                "failed_chunks", "cancelled_chunks", "publication_status", "published_lineage_id",
            )}
            result.update(
                lineage_id=lineage_id, recognition_complete=current["is_complete"],
                recognition_coverage=current["coverage"], recognized_source_ms=current["completed_ms"],
                coverage=current["published_source_ms"] / total_ms,
                completed_source_ms=current["published_source_ms"], remaining_source_ms=remaining,
                elapsed_seconds=elapsed, estimated_remaining_seconds=eta,
                eta_basis="current_run_new_recognition" if eta is not None else "insufficient_progress_or_terminal",
                resumed_source_ms=baseline_ms, newly_recognized_source_ms=new_ms,
                capture_duration_seconds=total_ms / playback_rate / 1000,
                source_duration_seconds=total_ms / 1000,
                capture_real_time_factor=source_rtf * playback_rate if source_rtf is not None else None,
                source_real_time_factor=source_rtf, real_time_factor=source_rtf,
                is_partial=bool(current["published_source_ms"]) and not complete, is_complete=complete,
                playback_rate=playback_rate, prepared_audio_reused=prepared.reused if prepared else False,
            )
            return result

        def report(value: float, message: str) -> None:
            self.repository.update_job(job_id, status="running", progress=max(0.0, min(value, 0.99)),
                                       message=message, result=evidence())

        try:
            source = self.repository.get_source(source_id)
            engine_name = str(options.get("engine", "demo"))
            engine = self.engines[engine_name]
            available, reason = engine.available()
            if not available:
                raise RuntimeError(reason)
            durations = resolve_source_durations(source, playback_rate=playback_rate)
            self.repository.update_source(source_id, status="processing")
            self.repository.update_job(job_id, status="running", progress=0.0,
                                       message="Preparing durable transcription", started=True,
                                       result=evidence())
            cancelled = cancellation.is_set
            normalize_speed = bool(options.get("normalize_speed", True))
            speed_normalized = normalize_speed and abs(playback_rate - 1.0) > 1e-6
            raw_path = Path(str(source["stored_path"])) if source.get("stored_path") else None
            if raw_path and raw_path.is_file():
                source_fingerprint = stream_sha256(raw_path, progress=report, cancelled=cancelled)
            else:
                durable = f"demo-source-v1|{source_id}|{source.get('created_at')}|{durations.source_duration_ms}"
                source_fingerprint = hashlib.sha256(durable.encode("utf-8")).hexdigest()
            if cancelled():
                raise InterruptedError("Transcription was cancelled")
            if requested_lineage_id:
                # Validate identity/compatibility BEFORE any retry changes to chunks.
                with self.repository.db.transaction() as connection:
                    requested = self.longform._require_lineage(connection, requested_lineage_id)
                    require_authoritative(connection, requested)
                    if requested["pipeline_fingerprint"] != pipeline_fingerprint(source_fingerprint, options):
                        raise LongFormConflictError("Requested lineage no longer matches source media/options")
                lineage_id = requested_lineage_id
            else:
                selection = self.longform.create_or_resume_lineage(
                    source_id=source_id, source_fingerprint=source_fingerprint,
                    duration_ms=durations.source_duration_ms, options=options,
                    resume=bool(options.get("resume", True)), force_new=bool(options.get("force_new_lineage", False)),
                )
                lineage_id = selection.lineage["id"]
            self.longform.attach_job(job_id, lineage_id)
            baseline_ms = self.longform.get_lineage(lineage_id)["completed_ms"]
            if options.get("retry_failed"):
                self.longform.retry_failed(lineage_id, max_attempts=int(options.get("max_chunk_attempts", 2)))

            def accepted(lineage: dict[str, Any], segments: list[dict[str, Any]]) -> None:
                self.projector.project(lineage_id, segments, model_id=str(lineage["model"]),
                    complete=bool(lineage["is_complete"]), approved_manual=approved)
                # Approval is consumed by this replacement. Later edits require
                # exact-key preservation or a new explicit decision.
                approved.clear()
                report(float(lineage["coverage"]), "Projected accepted transcription chunk")

            current = self.longform.get_lineage(lineage_id)
            if current["completed_chunks"]:
                accepted(current, self.longform.reconcile(lineage_id))
            report(float(current["coverage"]), "Lineage attached")
            if raw_path and raw_path.is_file() and engine_name != "demo":
                prepared = prepare_audio_cached(raw_path, self.settings.cache_dir, source_id=source_id,
                    source_fingerprint=source_fingerprint, ffmpeg_path=self.settings.ffmpeg_path,
                    playback_rate=playback_rate, normalize_speed=normalize_speed, progress=report, cancelled=cancelled)
            elif engine_name == "demo":
                demo_path = self.settings.cache_dir / source_id / "demo-recognition.wav"
                demo_path.parent.mkdir(parents=True, exist_ok=True)
                if not demo_path.exists():
                    demo_path.write_bytes(b"RIFF" + b"\0" * 128)
                prepared = PreparedAudio(demo_path, source_fingerprint, True)
            else:
                raise FileNotFoundError("The source media file is missing")

            def extract_demo(_, target: Path, **__: Any) -> Path:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(b"RIFF" + b"\0" * 128)
                return target

            runner = LongFormRunner(self.longform, window_extractor=extract_demo if engine_name == "demo" else extract_audio_window)
            result = runner.run(lineage_id, engine=engine, prepared_audio=prepared.path,
                cache_root=self.settings.cache_dir, options=options, playback_rate=playback_rate,
                speed_was_normalized=speed_normalized, progress=report, cancelled=cancelled,
                ffmpeg_path=self.settings.ffmpeg_path, accepted=accepted)
            if result.lineage["completed_chunks"]:
                accepted(result.lineage, result.segments)
            self.repository.update_source(source_id, status="ready")
            status = "completed" if evidence()["is_complete"] else "cancelled" if result.cancelled else "failed"
            final = evidence(status)
            self.repository.update_job(job_id, status=status, progress=final["coverage"],
                message="Completed durable transcription" if status == "completed" else "Partial durable transcription retained",
                result=final, error=None, finished=True)
        except InterruptedError as exc:
            self.repository.update_source(source_id, status="ready")
            self.repository.update_job(job_id, status="cancelled", message=str(exc),
                                       result=evidence("cancelled"), error=None, finished=True)
        except Exception as exc:
            try:
                self.repository.update_source(source_id, status="error")
            except Exception:
                pass
            final = evidence("failed")
            conflicts = self.projector.recovery_diagnostics(source_id)
            current_conflict = next((item for item in conflicts if item["lineage_id"] == lineage_id
                                     and item["recovery_status"] == "blocked"), None)
            if current_conflict:
                final["recovery_code"] = current_conflict["code"]
            self.repository.update_job(job_id, status="failed", message="Transcription failed",
                result=final, error=(f"{type(exc).__name__}: {exc}")[:4000], finished=True)
        finally:
            self.repository.db.close_thread_connection()

    def _run_transcription(
        self,
        job_id: str,
        source_id: str,
        options: dict[str, Any],
        cancellation: threading.Event,
    ) -> None:
        started = time.perf_counter()
        try:
            source = self.repository.get_source(source_id)
            self.repository.update_source(source_id, status="processing")
            self.repository.update_job(
                job_id,
                status="running",
                progress=0.01,
                message="Preparing transcription",
                started=True,
            )

            def is_cancelled() -> bool:
                return cancellation.is_set()

            def report(progress: float, message: str) -> None:
                bounded = max(0.0, min(float(progress), 0.99))
                self.repository.update_job(
                    job_id,
                    status="running",
                    progress=bounded,
                    message=message,
                )

            engine_name = str(options.get("engine", "demo"))
            engine = self.engines[engine_name]
            available, reason = engine.available()
            if not available:
                raise RuntimeError(reason)

            source_path_raw = source.get("stored_path")
            source_path = Path(source_path_raw) if source_path_raw else None
            playback_rate = float(
                options.get("playback_rate") or source.get("playback_rate") or 1.0
            )
            normalize_speed = bool(options.get("normalize_speed", True))
            speed_was_normalized = (
                normalize_speed and abs(playback_rate - 1.0) > 1e-6
            )

            if engine_name == "demo":
                audio_path = source_path or (
                    self.settings.cache_dir / f"{source_id}-demo.wav"
                )
                prepared_duration = int(
                    (source.get("duration_ms") or 30_000)
                    * (playback_rate if speed_was_normalized else 1.0)
                )
            else:
                if not source_path or not source_path.exists():
                    raise FileNotFoundError("The source media file is missing")
                audio_path = (
                    self.settings.cache_dir / source_id / "prepared-16k-mono.wav"
                )
                extract_audio(
                    source_path,
                    audio_path,
                    ffmpeg_path=self.settings.ffmpeg_path,
                    playback_rate=playback_rate,
                    normalize_speed=normalize_speed,
                    progress=report,
                    cancelled=is_cancelled,
                )
                prepared_duration = int(
                    (source.get("duration_ms") or 0)
                    * (playback_rate if speed_was_normalized else 1.0)
                ) or None

            if is_cancelled():
                raise InterruptedError("Transcription was cancelled")

            result = engine.transcribe(
                audio_path,
                model=str(options.get("model", "small")),
                language=options.get("language"),
                device=str(options.get("device", "auto")),
                compute_type=str(options.get("compute_type", "auto")),
                vad_filter=bool(options.get("vad_filter", True)),
                initial_prompt=options.get("initial_prompt"),
                progress=report,
                cancelled=is_cancelled,
                duration_ms=prepared_duration,
            )

            if is_cancelled():
                raise InterruptedError("Transcription was cancelled")

            normalized_segments: list[dict[str, Any]] = []
            for segment in result.segments:
                capture_start, capture_end, source_start, source_end = (
                    normalize_engine_segment(
                        start_ms=segment.start_ms,
                        end_ms=segment.end_ms,
                        playback_rate=playback_rate,
                        speed_was_normalized=speed_was_normalized,
                    )
                )
                words = []
                for word in segment.words:
                    wc_start, wc_end, ws_start, ws_end = normalize_engine_segment(
                        start_ms=word.start_ms,
                        end_ms=word.end_ms,
                        playback_rate=playback_rate,
                        speed_was_normalized=speed_was_normalized,
                    )
                    words.append(
                        {
                            "word": word.word,
                            "capture_start_ms": wc_start,
                            "capture_end_ms": wc_end,
                            "source_start_ms": ws_start,
                            "source_end_ms": ws_end,
                            "confidence": word.confidence,
                        }
                    )
                normalized_segments.append(
                    {
                        "capture_start_ms": capture_start,
                        "capture_end_ms": capture_end,
                        "source_start_ms": source_start,
                        "source_end_ms": source_end,
                        "text": segment.text,
                        "speaker": segment.speaker,
                        "language": segment.language or result.language,
                        "confidence": segment.confidence,
                        "words": words,
                    }
                )

            count = self.repository.replace_source_segments(
                source_id,
                normalized_segments,
                model_id=result.model_id,
            )
            elapsed = time.perf_counter() - started
            capture_duration_seconds = (source.get("duration_ms") or 0) / 1000
            if capture_duration_seconds <= 0 and result.duration_ms:
                capture_duration_seconds = (
                    float(result.duration_ms)
                    / (playback_rate if speed_was_normalized else 1.0)
                    / 1000
                )
            source_duration_seconds = capture_duration_seconds * playback_rate
            capture_realtime_factor = (
                elapsed / capture_duration_seconds
                if capture_duration_seconds > 0
                else None
            )
            source_realtime_factor = (
                elapsed / source_duration_seconds
                if source_duration_seconds > 0
                else None
            )
            self.repository.update_source(source_id, status="ready")
            self.repository.update_job(
                job_id,
                status="completed",
                progress=1.0,
                message=f"Completed {count} transcript segments",
                result={
                    "segment_count": count,
                    "model_id": result.model_id,
                    "language": result.language,
                    "language_probability": result.language_probability,
                    "elapsed_seconds": round(elapsed, 3),
                    "capture_duration_seconds": round(capture_duration_seconds, 3),
                    "source_duration_seconds": round(source_duration_seconds, 3),
                    "capture_real_time_factor": round(capture_realtime_factor, 4)
                    if capture_realtime_factor is not None
                    else None,
                    "source_real_time_factor": round(source_realtime_factor, 4)
                    if source_realtime_factor is not None
                    else None,
                    "real_time_factor": round(source_realtime_factor, 4)
                    if source_realtime_factor is not None
                    else None,
                    "playback_rate": playback_rate,
                    "speed_normalized": speed_was_normalized,
                },
                error=None,
                finished=True,
            )
        except InterruptedError as exc:
            try:
                self.repository.update_source(source_id, status="ready")
            except Exception:
                pass
            self.repository.update_job(
                job_id,
                status="cancelled",
                message=str(exc),
                error=None,
                finished=True,
            )
        except Exception as exc:
            try:
                self.repository.update_source(source_id, status="error")
            except Exception:
                pass
            detail = "".join(
                traceback.format_exception_only(type(exc), exc)
            ).strip()
            self.repository.update_job(
                job_id,
                status="failed",
                message="Transcription failed",
                error=detail[:4000],
                finished=True,
            )
        finally:
            self.repository.db.close_thread_connection()
