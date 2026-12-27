from __future__ import annotations

from pathlib import Path

import pytest

from media_transcriber.engines.whisper_cli import WhisperCliEngine


def test_external_whisper_cancellation_reaps_process(monkeypatch, tmp_path: Path):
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
    engine = WhisperCliEngine()
    monkeypatch.setattr(engine, "available", lambda: (True, "test"))
    monkeypatch.setattr(
        "media_transcriber.engines.whisper_cli.subprocess.Popen",
        lambda *args, **kwargs: process,
    )

    with pytest.raises(InterruptedError, match="cancelled"):
        engine.transcribe(
            tmp_path / "audio.wav",
            model="small",
            language=None,
            device="auto",
            compute_type="auto",
            vad_filter=True,
            initial_prompt=None,
            progress=lambda *_: None,
            cancelled=lambda: True,
            duration_ms=1000,
        )
    assert process.terminated is True
    assert process.wait_calls >= 1
