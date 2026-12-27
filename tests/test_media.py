from __future__ import annotations

import io
import shutil
import wave
from pathlib import Path

import pytest

from media_transcriber.services.media import extract_audio, extract_channel, ffprobe


FFMPEG_AVAILABLE = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def write_stereo_wav(path: Path, *, seconds: float = 0.12, rate: int = 16_000) -> None:
    frames = int(seconds * rate)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        payload = bytearray()
        for index in range(frames):
            left = 8_000 if index % 20 < 10 else -8_000
            right = 2_000 if index % 40 < 20 else -2_000
            payload.extend(int(left).to_bytes(2, "little", signed=True))
            payload.extend(int(right).to_bytes(2, "little", signed=True))
        wav.writeframes(payload)


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="FFmpeg is required")
def test_extract_audio_keeps_ffmpeg_compatible_temporary_suffix(tmp_path: Path):
    source = tmp_path / "stereo.wav"
    target = tmp_path / "prepared.wav"
    write_stereo_wav(source)

    extract_audio(source, target, playback_rate=2, normalize_speed=True)

    assert target.exists()
    assert not (tmp_path / "prepared.part.wav").exists()
    metadata = ffprobe(target)
    assert metadata["channels"] == 1
    assert metadata["sample_rate"] == 16_000


@pytest.mark.skipif(not FFMPEG_AVAILABLE, reason="FFmpeg is required")
def test_extract_physical_channels(tmp_path: Path):
    source = tmp_path / "stereo.wav"
    left = tmp_path / "left.wav"
    right = tmp_path / "right.wav"
    write_stereo_wav(source)

    extract_channel(source, left, channel_index=0)
    extract_channel(source, right, channel_index=1)

    assert ffprobe(left)["channels"] == 1
    assert ffprobe(right)["channels"] == 1
    assert left.read_bytes() != right.read_bytes()


def test_ffprobe_rejects_malformed_json(monkeypatch, tmp_path: Path):
    from subprocess import CompletedProcess

    from media_transcriber.services.media import MediaError

    monkeypatch.setattr(
        "media_transcriber.services.media.subprocess.run",
        lambda *args, **kwargs: CompletedProcess(args[0], 0, stdout="not-json", stderr=""),
    )
    with pytest.raises(MediaError, match="malformed JSON"):
        ffprobe(tmp_path / "media.wav")


def test_ffprobe_rejects_invalid_numeric_fields(monkeypatch, tmp_path: Path):
    import json
    from subprocess import CompletedProcess

    from media_transcriber.services.media import MediaError

    payload = {
        "streams": [
            {
                "codec_type": "audio",
                "codec_name": "pcm_s16le",
                "sample_rate": "invalid",
                "channels": 1,
            }
        ],
        "format": {"duration": "1", "size": "44", "bit_rate": "128000"},
    }
    monkeypatch.setattr(
        "media_transcriber.services.media.subprocess.run",
        lambda *args, **kwargs: CompletedProcess(
            args[0], 0, stdout=json.dumps(payload), stderr=""
        ),
    )
    with pytest.raises(MediaError, match="sample rate"):
        ffprobe(tmp_path / "media.wav")


def test_extract_audio_cancellation_reaps_process(monkeypatch, tmp_path: Path):
    from media_transcriber.services.media import extract_audio

    class FakeProcess:
        def __init__(self):
            self.returncode = None
            self.terminated = False
            self.wait_calls = 0

        def poll(self):
            return self.returncode

        def terminate(self):
            self.terminated = True
            self.returncode = -15

        def kill(self):
            self.returncode = -9

        def wait(self, timeout=None):
            self.wait_calls += 1
            return self.returncode

    process = FakeProcess()
    monkeypatch.setattr(
        "media_transcriber.services.media.subprocess.Popen",
        lambda *args, **kwargs: process,
    )
    with pytest.raises(InterruptedError, match="cancelled"):
        extract_audio(
            tmp_path / "source.wav",
            tmp_path / "prepared.wav",
            cancelled=lambda: True,
        )
    assert process.terminated is True
    assert process.wait_calls >= 1
    assert not (tmp_path / "prepared.part.wav").exists()


def test_media_utilities_and_waveform(tmp_path: Path):
    from media_transcriber.services.media import (
        copy_file,
        media_disk_usage,
        safe_filename,
        waveform_peaks,
    )

    assert safe_filename(" strange name?.WAV ").startswith("strange-name")
    source = tmp_path / "source.bin"
    source.write_bytes(b"abc")
    target = tmp_path / "nested" / "copy.bin"
    assert copy_file(source, target) == target
    assert target.read_bytes() == b"abc"
    assert media_disk_usage(target) == 3
    assert media_disk_usage(tmp_path) >= 6

    if FFMPEG_AVAILABLE:
        wav = tmp_path / "waveform.wav"
        write_stereo_wav(wav)
        peaks = waveform_peaks(wav, points=32)
        assert len(peaks) <= 32
        assert max(peaks) > 0


def test_extract_channel_rejects_negative_index(tmp_path: Path):
    with pytest.raises(ValueError, match="zero or greater"):
        extract_channel(
            tmp_path / "source.wav",
            tmp_path / "target.wav",
            channel_index=-1,
        )


def test_extract_audio_reports_backend_failure(monkeypatch, tmp_path: Path):
    from media_transcriber.services.media import MediaError, extract_audio

    class FailedProcess:
        returncode = 1

        def poll(self):
            return 1

        def wait(self, timeout=None):
            return 1

    def fake_popen(*args, **kwargs):
        kwargs["stderr"].write(b"decoder failed")
        kwargs["stderr"].flush()
        return FailedProcess()

    monkeypatch.setattr(
        "media_transcriber.services.media.subprocess.Popen", fake_popen
    )
    with pytest.raises(MediaError, match="decoder failed"):
        from media_transcriber.services.media import extract_audio

        extract_audio(tmp_path / "source.wav", tmp_path / "prepared.wav")


def test_ffprobe_missing_executable_is_actionable(monkeypatch, tmp_path: Path):
    from media_transcriber.services.media import MediaError

    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(
        "media_transcriber.services.media.subprocess.run", missing
    )
    with pytest.raises(MediaError, match="ffprobe was not found"):
        ffprobe(tmp_path / "source.wav")
