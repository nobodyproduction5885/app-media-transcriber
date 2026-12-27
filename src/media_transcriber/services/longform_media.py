from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from .media import MediaError, extract_audio

ProgressCallback = Callable[[float, str], None]
CancellationCallback = Callable[[], bool]


@dataclass(frozen=True, slots=True)
class PreparedAudio:
    path: Path
    fingerprint: str
    reused: bool


def stream_sha256(
    path: Path,
    *,
    chunk_bytes: int = 4 * 1024 * 1024,
    progress: ProgressCallback | None = None,
    cancelled: CancellationCallback | None = None,
) -> str:
    """Hash a source incrementally without loading long media into memory."""

    if chunk_bytes < 64 * 1024:
        raise ValueError("chunk_bytes must be at least 65536")
    try:
        size = path.stat().st_size
    except FileNotFoundError as exc:
        raise MediaError("The source media file is missing") from exc
    if not path.is_file():
        raise MediaError("The source media path is not a regular file")

    digest = hashlib.sha256()
    completed = 0
    with path.open("rb") as stream:
        while True:
            if cancelled and cancelled():
                raise InterruptedError("Source hashing was cancelled")
            block = stream.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
            completed += len(block)
            if progress and size > 0:
                progress(min(0.03, 0.03 * completed / size), "Hashing source media")
    return digest.hexdigest()


def prepared_audio_fingerprint(
    *,
    source_fingerprint: str,
    playback_rate: float,
    normalize_speed: bool,
    sample_rate: int = 16_000,
    channels: int = 1,
) -> str:
    if not source_fingerprint.strip():
        raise ValueError("source_fingerprint cannot be blank")
    if playback_rate <= 0:
        raise ValueError("playback_rate must be greater than zero")
    if sample_rate <= 0 or channels <= 0:
        raise ValueError("sample_rate and channels must be greater than zero")
    payload = {
        "schema": "prepared-audio-v1",
        "source_fingerprint": source_fingerprint,
        "playback_rate": round(float(playback_rate), 8),
        "normalize_speed": bool(normalize_speed),
        "sample_rate": int(sample_rate),
        "channels": int(channels),
        "codec": "pcm_s16le",
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def prepare_audio_cached(
    source_path: Path,
    cache_dir: Path,
    *,
    source_id: str,
    source_fingerprint: str,
    ffmpeg_path: str = "ffmpeg",
    playback_rate: float = 1.0,
    normalize_speed: bool = True,
    sample_rate: int = 16_000,
    channels: int = 1,
    progress: ProgressCallback | None = None,
    cancelled: CancellationCallback | None = None,
) -> PreparedAudio:
    """Prepare reusable recognition PCM under a content/options fingerprint."""

    fingerprint = prepared_audio_fingerprint(
        source_fingerprint=source_fingerprint,
        playback_rate=playback_rate,
        normalize_speed=normalize_speed,
        sample_rate=sample_rate,
        channels=channels,
    )
    target = cache_dir / source_id / f"prepared-{fingerprint}.wav"
    if target.is_file() and target.stat().st_size > 44:
        if progress:
            progress(0.18, "Reusing prepared recognition audio")
        return PreparedAudio(target, fingerprint, True)
    target.unlink(missing_ok=True)
    extract_audio(
        source_path,
        target,
        ffmpeg_path=ffmpeg_path,
        sample_rate=sample_rate,
        channels=channels,
        playback_rate=playback_rate,
        normalize_speed=normalize_speed,
        progress=progress,
        cancelled=cancelled,
    )
    if not target.is_file() or target.stat().st_size <= 44:
        target.unlink(missing_ok=True)
        raise MediaError("Prepared recognition audio was not created correctly")
    return PreparedAudio(target, fingerprint, False)


def extract_audio_window(
    prepared_path: Path,
    target_path: Path,
    *,
    start_ms: int,
    end_ms: int,
    ffmpeg_path: str = "ffmpeg",
    progress: ProgressCallback | None = None,
    cancelled: CancellationCallback | None = None,
) -> Path:
    """Extract a bounded PCM window from already prepared recognition audio."""

    start_ms = int(start_ms)
    end_ms = int(end_ms)
    if start_ms < 0 or end_ms <= start_ms:
        raise ValueError("Audio window must have non-negative start and positive duration")
    if not prepared_path.is_file():
        raise MediaError("Prepared recognition audio is missing")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = target_path.with_name(f"{target_path.stem}.{os.getpid()}.part.wav")
    temporary.unlink(missing_ok=True)
    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start_ms / 1000:.6f}",
        "-i",
        str(prepared_path),
        "-t",
        f"{(end_ms - start_ms) / 1000:.6f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(temporary),
    ]
    if progress:
        progress(0.2, "Extracting recognition chunk")
    with tempfile.TemporaryFile(mode="w+b") as stderr_stream:
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.DEVNULL,
                stderr=stderr_stream,
            )
        except FileNotFoundError as exc:
            raise MediaError(
                "ffmpeg was not found. Install FFmpeg and add it to PATH."
            ) from exc
        try:
            while process.poll() is None:
                if cancelled and cancelled():
                    _terminate_and_reap(process)
                    raise InterruptedError("Recognition-window extraction was cancelled")
                try:
                    process.wait(timeout=0.15)
                except subprocess.TimeoutExpired:
                    continue
            process.wait()
        except BaseException:
            if process.poll() is None:
                _terminate_and_reap(process)
            temporary.unlink(missing_ok=True)
            raise
        stderr_stream.seek(0)
        stderr = stderr_stream.read().decode("utf-8", errors="replace")
    if process.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise MediaError(stderr.strip() or "ffmpeg recognition-window extraction failed")
    os.replace(temporary, target_path)
    if not target_path.is_file() or target_path.stat().st_size <= 44:
        target_path.unlink(missing_ok=True)
        raise MediaError("Recognition chunk was not created correctly")
    return target_path


def remove_cache_files(paths: Iterable[Path], *, cache_root: Path) -> dict[str, int]:
    """Remove only files contained by the configured cache root."""

    root = cache_root.resolve()
    removed = 0
    missing = 0
    rejected = 0
    for path in paths:
        candidate = Path(path)
        try:
            resolved = candidate.resolve(strict=False)
            resolved.relative_to(root)
        except (OSError, ValueError):
            rejected += 1
            continue
        try:
            resolved.unlink()
            removed += 1
        except FileNotFoundError:
            missing += 1
        except IsADirectoryError:
            rejected += 1
    return {"removed": removed, "missing": missing, "rejected": rejected}


def wait_for_stable_file(
    path: Path,
    *,
    timeout_seconds: float = 5.0,
    poll_seconds: float = 0.05,
) -> bool:
    """Return once two consecutive size observations match and are non-empty."""

    deadline = time.monotonic() + max(0.0, timeout_seconds)
    previous: int | None = None
    while time.monotonic() <= deadline:
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            size = 0
        if size > 44 and size == previous:
            return True
        previous = size
        time.sleep(max(0.001, poll_seconds))
    return False


def _terminate_and_reap(
    process: subprocess.Popen[Any], *, timeout: float = 4.0
) -> None:
    if process.poll() is not None:
        process.wait()
        return
    process.terminate()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=timeout)
