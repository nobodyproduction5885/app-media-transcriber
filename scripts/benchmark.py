from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from media_transcriber.config import Settings
from media_transcriber.engines import engine_registry
from media_transcriber.services.media import extract_audio, ffprobe


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark one media file")
    parser.add_argument("media", type=Path)
    parser.add_argument("--engine", default="faster-whisper", choices=list(engine_registry()))
    parser.add_argument("--model", default="small")
    parser.add_argument("--language")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compute-type", default="auto")
    parser.add_argument("--playback-rate", type=float, default=1.0)
    parser.add_argument("--normalize-speed", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-vad", action="store_true")
    parser.add_argument("--initial-prompt")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    media = args.media.expanduser().resolve()
    if not media.exists():
        parser.error(f"Media file does not exist: {media}")

    settings = Settings.load()
    metadata = ffprobe(media, settings.ffprobe_path)
    if not metadata["has_audio"]:
        parser.error("The file has no readable audio stream")
    engine = engine_registry()[args.engine]
    available, detail = engine.available()
    if not available:
        parser.error(detail)

    events: list[dict[str, object]] = []
    benchmark_start = time.perf_counter()

    def progress(value: float, message: str) -> None:
        elapsed = time.perf_counter() - benchmark_start
        event = {"progress": round(value, 4), "message": message, "elapsed": round(elapsed, 3)}
        events.append(event)
        print(f"[{value:6.1%}] {message}")

    with tempfile.TemporaryDirectory(prefix="media-transcriber-benchmark-") as temp:
        prepared = Path(temp) / "prepared.wav"
        prepare_start = time.perf_counter()
        extract_audio(
            media,
            prepared,
            ffmpeg_path=settings.ffmpeg_path,
            playback_rate=args.playback_rate,
            normalize_speed=args.normalize_speed,
            progress=progress,
        )
        preparation_seconds = time.perf_counter() - prepare_start
        prepared_duration_ms = int(
            (metadata["duration_ms"] or 0)
            * (args.playback_rate if args.normalize_speed else 1.0)
        ) or None
        transcription_start = time.perf_counter()
        result = engine.transcribe(
            prepared,
            model=args.model,
            language=args.language,
            device=args.device,
            compute_type=args.compute_type,
            vad_filter=not args.no_vad,
            initial_prompt=args.initial_prompt,
            progress=progress,
            cancelled=lambda: False,
            duration_ms=prepared_duration_ms,
        )
        transcription_seconds = time.perf_counter() - transcription_start

    total_seconds = time.perf_counter() - benchmark_start
    capture_seconds = (metadata["duration_ms"] or 0) / 1000
    source_seconds = capture_seconds * args.playback_rate
    payload = {
        "schema_version": 1,
        "media": str(media),
        "media_bytes": media.stat().st_size,
        "capture_duration_seconds": capture_seconds,
        "source_duration_seconds": source_seconds,
        "playback_rate": args.playback_rate,
        "speed_normalized": args.normalize_speed and args.playback_rate != 1,
        "engine": args.engine,
        "model": args.model,
        "model_id": result.model_id,
        "language": result.language,
        "language_probability": result.language_probability,
        "segment_count": len(result.segments),
        "word_count": sum(len(segment.words) for segment in result.segments),
        "preparation_seconds": round(preparation_seconds, 3),
        "transcription_seconds": round(transcription_seconds, 3),
        "total_seconds": round(total_seconds, 3),
        "transcription_capture_real_time_factor": round(transcription_seconds / capture_seconds, 5)
        if capture_seconds
        else None,
        "transcription_source_real_time_factor": round(transcription_seconds / source_seconds, 5)
        if source_seconds
        else None,
        "total_capture_real_time_factor": round(total_seconds / capture_seconds, 5)
        if capture_seconds
        else None,
        "total_source_real_time_factor": round(total_seconds / source_seconds, 5)
        if source_seconds
        else None,
        "events": events,
    }
    rendered = json.dumps(payload, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
