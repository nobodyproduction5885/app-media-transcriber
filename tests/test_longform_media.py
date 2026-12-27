from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from media_transcriber.services.longform_media import (
    extract_audio_window,
    prepare_audio_cached,
    prepared_audio_fingerprint,
    remove_cache_files,
    stream_sha256,
    wait_for_stable_file,
)
from media_transcriber.services.media import ffprobe


def make_fixture(path: Path, duration: float = 4.0) -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={duration}",
            "-ac",
            "2",
            str(path),
        ],
        check=True,
    )


def test_stream_sha256_is_stable_and_cancellable(tmp_path: Path):
    path = tmp_path / "source.bin"
    path.write_bytes(b"abc" * 100_000)
    assert stream_sha256(path) == stream_sha256(path)
    with pytest.raises(InterruptedError):
        stream_sha256(path, chunk_bytes=65_536, cancelled=lambda: True)


def test_prepared_fingerprint_tracks_timing_options():
    base = prepared_audio_fingerprint(
        source_fingerprint="abc", playback_rate=1.0, normalize_speed=True
    )
    assert base == prepared_audio_fingerprint(
        source_fingerprint="abc", playback_rate=1.0, normalize_speed=True
    )
    assert base != prepared_audio_fingerprint(
        source_fingerprint="abc", playback_rate=2.0, normalize_speed=True
    )
    assert base != prepared_audio_fingerprint(
        source_fingerprint="abc", playback_rate=1.0, normalize_speed=False
    )


def test_prepare_cache_and_extract_bounded_window(tmp_path: Path):
    source = tmp_path / "source.wav"
    make_fixture(source)
    source_hash = stream_sha256(source)
    first = prepare_audio_cached(
        source,
        tmp_path / "cache",
        source_id="source-1",
        source_fingerprint=source_hash,
    )
    assert first.reused is False
    metadata = ffprobe(first.path)
    assert metadata["sample_rate"] == 16_000
    assert metadata["channels"] == 1

    second = prepare_audio_cached(
        source,
        tmp_path / "cache",
        source_id="source-1",
        source_fingerprint=source_hash,
    )
    assert second.reused is True
    assert second.path == first.path

    chunk = extract_audio_window(
        first.path,
        tmp_path / "cache" / "source-1" / "chunk.wav",
        start_ms=1_000,
        end_ms=3_000,
    )
    chunk_metadata = ffprobe(chunk)
    assert 1_900 <= int(chunk_metadata["duration_ms"]) <= 2_100
    assert chunk_metadata["sample_rate"] == 16_000
    assert chunk_metadata["channels"] == 1


def test_extract_window_rejects_invalid_geometry(tmp_path: Path):
    source = tmp_path / "source.wav"
    make_fixture(source, duration=1)
    with pytest.raises(ValueError):
        extract_audio_window(source, tmp_path / "out.wav", start_ms=100, end_ms=100)


def test_remove_cache_files_is_contained(tmp_path: Path):
    root = tmp_path / "cache"
    root.mkdir()
    inside = root / "inside.wav"
    inside.write_bytes(b"x")
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"x")
    missing = root / "missing.wav"
    result = remove_cache_files([inside, outside, missing], cache_root=root)
    assert result == {"removed": 1, "missing": 1, "rejected": 1}
    assert not inside.exists()
    assert outside.exists()


def test_wait_for_stable_file(tmp_path: Path):
    path = tmp_path / "stable.wav"
    path.write_bytes(b"x" * 100)
    assert wait_for_stable_file(path, timeout_seconds=0.2, poll_seconds=0.01)
    assert not wait_for_stable_file(
        tmp_path / "missing.wav", timeout_seconds=0.03, poll_seconds=0.005
    )
