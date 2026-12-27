from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

from .clockmap import build_atempo_chain


class MediaError(RuntimeError):
    pass


def safe_filename(name: str) -> str:
    stem = Path(name).stem
    suffix = Path(name).suffix.lower()
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-._") or "media"
    suffix = re.sub(r"[^A-Za-z0-9.]", "", suffix)[:12]
    return f"{stem[:100]}{suffix}"


def _optional_int(value: Any, *, field: str) -> int | None:
    if value in (None, ""):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise MediaError(f"ffprobe returned an invalid {field}") from exc
    if parsed < 0:
        raise MediaError(f"ffprobe returned a negative {field}")
    return parsed


def _optional_duration_ms(value: Any) -> int | None:
    if value in (None, ""):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError) as exc:
        raise MediaError("ffprobe returned an invalid duration") from exc
    if not math.isfinite(seconds) or seconds < 0:
        raise MediaError("ffprobe returned an invalid duration")
    return int(seconds * 1000)


def ffprobe(path: Path, ffprobe_path: str = "ffprobe") -> dict[str, Any]:
    command = [
        ffprobe_path,
        "-v",
        "error",
        "-show_entries",
        "format=duration,format_name,size,bit_rate:stream=index,codec_type,codec_name,sample_rate,channels,channel_layout,duration,width,height",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except FileNotFoundError as exc:
        raise MediaError("ffprobe was not found. Install FFmpeg and add it to PATH.") from exc
    except subprocess.CalledProcessError as exc:
        raise MediaError(exc.stderr.strip() or "ffprobe could not inspect the media") from exc
    except subprocess.TimeoutExpired as exc:
        raise MediaError("ffprobe timed out while inspecting the media") from exc

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise MediaError("ffprobe returned malformed JSON") from exc
    if not isinstance(payload, dict):
        raise MediaError("ffprobe returned an unexpected response")
    streams = payload.get("streams", [])
    format_info = payload.get("format", {})
    if not isinstance(streams, list) or not isinstance(format_info, dict):
        raise MediaError("ffprobe returned an unexpected response")
    audio_stream = next(
        (
            stream
            for stream in streams
            if isinstance(stream, dict) and stream.get("codec_type") == "audio"
        ),
        None,
    )
    video_stream = next(
        (
            stream
            for stream in streams
            if isinstance(stream, dict) and stream.get("codec_type") == "video"
        ),
        None,
    )
    duration = format_info.get("duration") or (audio_stream or {}).get("duration")
    return {
        "duration_ms": _optional_duration_ms(duration),
        "sample_rate": _optional_int(
            (audio_stream or {}).get("sample_rate"), field="sample rate"
        ),
        "channels": _optional_int(
            (audio_stream or {}).get("channels"), field="channel count"
        ),
        "codec": (audio_stream or {}).get("codec_name"),
        "has_audio": audio_stream is not None,
        "has_video": video_stream is not None,
        "format": format_info.get("format_name"),
        "size": _optional_int(format_info.get("size"), field="file size") or 0,
        "bit_rate": _optional_int(format_info.get("bit_rate"), field="bit rate") or 0,
        "video": video_stream or None,
        "audio": audio_stream or None,
        "raw": payload,
    }


def _terminate_and_reap(process: subprocess.Popen[Any], *, timeout: float = 4) -> None:
    if process.poll() is not None:
        process.wait()
        return
    process.terminate()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=timeout)


def extract_audio(
    source_path: Path,
    target_path: Path,
    *,
    ffmpeg_path: str = "ffmpeg",
    sample_rate: int = 16_000,
    channels: int = 1,
    playback_rate: float = 1.0,
    normalize_speed: bool = True,
    progress: Callable[[float, str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Path:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_media_path(target_path)
    temporary.unlink(missing_ok=True)

    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source_path),
    ]
    if normalize_speed and abs(playback_rate - 1.0) > 1e-6:
        command.extend(["-af", build_atempo_chain(1.0 / playback_rate)])
    command.extend(
        [
            "-vn",
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(temporary),
        ]
    )

    if progress:
        progress(0.04, "Decoding and normalizing audio")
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

        while process.poll() is None:
            if cancelled and cancelled():
                _terminate_and_reap(process)
                temporary.unlink(missing_ok=True)
                raise InterruptedError("Audio preparation was cancelled")
            try:
                process.wait(timeout=0.15)
            except subprocess.TimeoutExpired:
                continue

        process.wait()
        stderr_stream.seek(0)
        stderr = stderr_stream.read().decode("utf-8", errors="replace")
    if process.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise MediaError(stderr.strip() or "ffmpeg audio extraction failed")
    os.replace(temporary, target_path)
    if progress:
        progress(0.18, "Audio prepared")
    return target_path


def extract_channel(
    source_path: Path,
    target_path: Path,
    *,
    channel_index: int,
    ffmpeg_path: str = "ffmpeg",
) -> Path:
    """Extract one physical channel as a mono PCM WAV without changing timing."""
    if channel_index < 0:
        raise ValueError("channel_index must be zero or greater")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_media_path(target_path)
    temporary.unlink(missing_ok=True)
    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source_path),
        "-map",
        "0:a:0",
        "-vn",
        "-af",
        f"pan=mono|c0=c{channel_index}",
        "-c:a",
        "pcm_s16le",
        str(temporary),
    ]
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60 * 60,
        )
    except FileNotFoundError as exc:
        raise MediaError("ffmpeg was not found. Install FFmpeg and add it to PATH.") from exc
    except subprocess.TimeoutExpired as exc:
        temporary.unlink(missing_ok=True)
        raise MediaError("ffmpeg timed out while extracting an audio channel") from exc
    if result.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise MediaError(
            result.stderr.strip() or f"Could not extract channel {channel_index + 1}"
        )
    os.replace(temporary, target_path)
    return target_path


def _temporary_media_path(target_path: Path) -> Path:
    """Return a sibling temporary path that keeps the media suffix for FFmpeg."""
    suffix = target_path.suffix or ".wav"
    return target_path.with_name(f"{target_path.stem}.part{suffix}")


def waveform_peaks(
    path: Path,
    *,
    ffmpeg_path: str = "ffmpeg",
    points: int = 640,
    duration_ms: int | None = None,
) -> list[float]:
    """Generate compact absolute-peak data from a bounded mono PCM preview."""
    points = max(32, min(points, 4000))
    preview_seconds = 20 * 60
    command = [
        ffmpeg_path,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-t",
        str(preview_seconds),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "4000",
        "-f",
        "s16le",
        "pipe:1",
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, timeout=120)
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return []
    raw = result.stdout
    sample_count = len(raw) // 2
    if sample_count == 0:
        return []
    bucket_size = max(1, math.ceil(sample_count / points))
    peaks: list[float] = []
    for offset in range(0, sample_count, bucket_size):
        end = min(sample_count, offset + bucket_size)
        peak = 0
        for index in range(offset, end):
            value = struct.unpack_from("<h", raw, index * 2)[0]
            peak = max(peak, abs(value))
        peaks.append(round(peak / 32768, 4))
    if len(peaks) > points:
        peaks = peaks[:points]
    return peaks


def media_disk_usage(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    if path.exists():
        for child in path.rglob("*"):
            if child.is_file():
                total += child.stat().st_size
    return total


def copy_file(source: Path, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    shutil.copyfile(source, temporary)
    os.replace(temporary, target)
    return target
