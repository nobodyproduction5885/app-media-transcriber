from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .engines.base import TranscriptionEngine, TranscriptionResult
from .longform import LongFormStore
from .longform_base import LongFormConflictError
from .services.longform_media import extract_audio_window
from .services.media import MediaError

ProgressCallback = Callable[[float, str], None]
CancellationCallback = Callable[[], bool]
AcceptedCallback = Callable[[dict[str, Any], list[dict[str, Any]]], None]
WindowExtractor = Callable[..., Path]


@dataclass(frozen=True, slots=True)
class LongFormRunResult:
    lineage: dict[str, Any]
    segments: list[dict[str, Any]]
    cancelled: bool


class LongFormRunner:
    """Execute one durable lineage using bounded recognition windows.

    The runner is dependency-injected and synchronous by design. The existing
    JobManager can own threading, job records, and cancellation while this class
    owns per-chunk execution and durable state transitions.
    """

    def __init__(
        self,
        store: LongFormStore,
        *,
        window_extractor: WindowExtractor = extract_audio_window,
    ):
        self.store = store
        self.window_extractor = window_extractor

    def run(
        self,
        lineage_id: str,
        *,
        engine: TranscriptionEngine,
        prepared_audio: Path,
        cache_root: Path,
        options: Mapping[str, Any],
        playback_rate: float,
        speed_was_normalized: bool,
        progress: ProgressCallback | None = None,
        cancelled: CancellationCallback | None = None,
        ffmpeg_path: str = "ffmpeg",
        accepted: AcceptedCallback | None = None,
    ) -> LongFormRunResult:
        if playback_rate <= 0:
            raise ValueError("playback_rate must be greater than zero")
        lineage = self.store.get_lineage(lineage_id)
        if lineage["source_id"] == "":
            raise ValueError("lineage source cannot be blank")
        available, detail = engine.available()
        if not available:
            raise RuntimeError(detail)

        cache_dir = cache_root / lineage_id / "chunks"
        cache_dir.mkdir(parents=True, exist_ok=True)
        was_cancelled = False

        while True:
            if cancelled and cancelled():
                was_cancelled = True
                break
            chunk = self.store.claim_next_chunk(lineage_id)
            if chunk is None:
                break
            chunk_path = cache_dir / f"chunk-{int(chunk['chunk_index']):06d}.wav"
            try:
                extract_start, extract_end = self._extraction_window(
                    chunk,
                    playback_rate=playback_rate,
                    speed_was_normalized=speed_was_normalized,
                )
                if not chunk_path.is_file() or chunk_path.stat().st_size <= 44:
                    self.window_extractor(
                        prepared_audio,
                        chunk_path,
                        start_ms=extract_start,
                        end_ms=extract_end,
                        ffmpeg_path=ffmpeg_path,
                        progress=None,
                        cancelled=cancelled,
                    )
                self.store.set_chunk_cache_path(chunk["id"], chunk_path)
                if cancelled and cancelled():
                    raise InterruptedError("Long-form transcription was cancelled")

                def report(local_progress: float, message: str) -> None:
                    if not progress:
                        return
                    current = self.store.get_lineage(lineage_id)
                    chunk_weight = 1 / max(1, int(current["total_chunks"]))
                    overall = min(
                        0.999,
                        float(current["coverage"])
                        + max(0.0, min(float(local_progress), 1.0)) * chunk_weight,
                    )
                    progress(overall, message)

                result = engine.transcribe(
                    chunk_path,
                    model=str(options.get("model") or lineage["model"]),
                    language=options.get("language"),
                    device=str(options.get("device") or "auto"),
                    compute_type=str(options.get("compute_type") or "auto"),
                    vad_filter=bool(options.get("vad_filter", True)),
                    initial_prompt=options.get("initial_prompt"),
                    progress=report,
                    cancelled=cancelled or (lambda: False),
                    duration_ms=extract_end - extract_start,
                )
                normalized = self._normalize_result(
                    result,
                    chunk,
                    playback_rate=playback_rate,
                    speed_was_normalized=speed_was_normalized,
                )
            except InterruptedError as exc:
                self.store.cancel_chunk(chunk["id"], reason=str(exc))
                was_cancelled = True
                break
            except Exception as exc:
                lineage = self.store.fail_chunk(
                    chunk["id"],
                    error=f"{type(exc).__name__}: {exc}",
                    retryable=not isinstance(
                        exc, (ValueError, FileNotFoundError, MediaError, LongFormConflictError)
                    ),
                )
                if progress:
                    progress(float(lineage["coverage"]), "Chunk attempt failed")
                continue

            # Acceptance is the durability boundary. Cleanup and presentation
            # callbacks must never turn an accepted chunk back into a failure.
            lineage = self.store.complete_chunk(
                chunk["id"],
                result=normalized,
                cache_path=chunk_path,
            )
            if accepted:
                accepted(lineage, self.store.reconcile(lineage_id))
            try:
                chunk_path.unlink(missing_ok=True)
            except OSError:
                pass
            else:
                try:
                    self.store.set_chunk_cache_path(chunk["id"], None)
                except Exception:
                    # A stale missing cache path is safe and can be cleared by the
                    # explicit cleanup workflow. The accepted transcript remains.
                    pass
            if progress:
                try:
                    progress(float(lineage["coverage"]), "Accepted transcription chunk")
                except Exception:
                    pass

        lineage = self.store.get_lineage(lineage_id)
        return LongFormRunResult(
            lineage=lineage,
            segments=self.store.reconcile(lineage_id),
            cancelled=was_cancelled,
        )

    @staticmethod
    def _extraction_window(
        chunk: Mapping[str, Any],
        *,
        playback_rate: float,
        speed_was_normalized: bool,
    ) -> tuple[int, int]:
        source_start = int(chunk["decode_start_ms"])
        source_end = int(chunk["decode_end_ms"])
        if speed_was_normalized:
            return source_start, source_end
        return (
            max(0, round(source_start / playback_rate)),
            max(1, round(source_end / playback_rate)),
        )

    @staticmethod
    def _normalize_result(
        result: TranscriptionResult,
        chunk: Mapping[str, Any],
        *,
        playback_rate: float,
        speed_was_normalized: bool,
    ) -> dict[str, Any]:
        decode_source_start = float(chunk["decode_start_ms"])
        decode_capture_start = decode_source_start / playback_rate
        segments: list[dict[str, Any]] = []
        for segment in result.segments:
            capture_start, source_start = LongFormRunner._map_local_time(
                float(segment.start_ms),
                decode_source_start=decode_source_start,
                decode_capture_start=decode_capture_start,
                playback_rate=playback_rate,
                speed_was_normalized=speed_was_normalized,
            )
            capture_end, source_end = LongFormRunner._map_local_time(
                float(segment.end_ms),
                decode_source_start=decode_source_start,
                decode_capture_start=decode_capture_start,
                playback_rate=playback_rate,
                speed_was_normalized=speed_was_normalized,
            )
            words = []
            for item in segment.words:
                word_capture_start, word_source_start = LongFormRunner._map_local_time(
                    float(item.start_ms),
                    decode_source_start=decode_source_start,
                    decode_capture_start=decode_capture_start,
                    playback_rate=playback_rate,
                    speed_was_normalized=speed_was_normalized,
                )
                word_capture_end, word_source_end = LongFormRunner._map_local_time(
                    float(item.end_ms),
                    decode_source_start=decode_source_start,
                    decode_capture_start=decode_capture_start,
                    playback_rate=playback_rate,
                    speed_was_normalized=speed_was_normalized,
                )
                words.append(
                    {
                        "word": item.word,
                        "capture_start_ms": word_capture_start,
                        "capture_end_ms": word_capture_end,
                        "source_start_ms": word_source_start,
                        "source_end_ms": word_source_end,
                        "confidence": item.confidence,
                    }
                )
            segments.append(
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
                    "provenance": {
                        "model_id": result.model_id,
                        "language_probability": result.language_probability,
                        "chunk_index": int(chunk["chunk_index"]),
                        "decode_start_ms": int(chunk["decode_start_ms"]),
                        "decode_end_ms": int(chunk["decode_end_ms"]),
                    },
                }
            )
        return {
            "model_id": result.model_id,
            "language": result.language,
            "language_probability": result.language_probability,
            "duration_ms": result.duration_ms,
            "segments": segments,
        }

    @staticmethod
    def _map_local_time(
        local_ms: float,
        *,
        decode_source_start: float,
        decode_capture_start: float,
        playback_rate: float,
        speed_was_normalized: bool,
    ) -> tuple[float, float]:
        if speed_was_normalized:
            source_ms = decode_source_start + local_ms
            capture_ms = decode_capture_start + local_ms / playback_rate
        else:
            capture_ms = decode_capture_start + local_ms
            source_ms = decode_source_start + local_ms * playback_rate
        return capture_ms, source_ms
