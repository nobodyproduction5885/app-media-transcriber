from __future__ import annotations

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from media_transcriber.engines.faster_whisper import FasterWhisperEngine
from media_transcriber.engines.whisper_cli import WhisperCliEngine


def test_faster_whisper_reports_unavailable_and_fails(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(
        "media_transcriber.engines.faster_whisper.importlib.util.find_spec",
        lambda _: None,
    )
    engine = FasterWhisperEngine()
    available, detail = engine.available()
    assert available is False
    assert "pip install" in detail
    with pytest.raises(RuntimeError, match="pip install"):
        engine.transcribe(
            tmp_path / "audio.wav",
            model="small",
            language=None,
            device="auto",
            compute_type="auto",
            vad_filter=True,
            initial_prompt=None,
            progress=lambda *_: None,
            cancelled=lambda: False,
            duration_ms=1000,
        )


def test_faster_whisper_adapter_maps_segments_and_progress(monkeypatch, tmp_path: Path):
    class FakeWord:
        word = " hello "
        start = 0.1
        end = 0.5
        probability = 0.8

    class FakeSegment:
        start = 0.0
        end = 1.0
        text = " hello world "
        words = [FakeWord()]
        avg_logprob = -0.2

    class FakeModel:
        def __init__(self, model, *, device, compute_type):
            assert model == "small"
            assert device == "auto"
            assert compute_type == "default"

        def transcribe(self, path, **kwargs):
            assert Path(path).name == "audio.wav"
            assert kwargs["word_timestamps"] is True
            return iter([FakeSegment()]), SimpleNamespace(
                language="en", language_probability=0.99, duration=1.0
            )

    fake_module = ModuleType("faster_whisper")
    fake_module.WhisperModel = FakeModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_module)
    monkeypatch.setattr(
        "media_transcriber.engines.faster_whisper.importlib.util.find_spec",
        lambda _: object(),
    )
    progress = []
    result = FasterWhisperEngine().transcribe(
        tmp_path / "audio.wav",
        model="small",
        language=None,
        device="auto",
        compute_type="auto",
        vad_filter=True,
        initial_prompt="domain words",
        progress=lambda value, message: progress.append((value, message)),
        cancelled=lambda: False,
        duration_ms=1000,
    )
    assert result.language == "en"
    assert result.model_id == "faster-whisper:small:auto:default"
    assert result.segments[0].text == "hello world"
    assert result.segments[0].words[0].word == "hello"
    assert result.segments[0].confidence == pytest.approx(0.8)
    assert progress[-1][0] == pytest.approx(0.92)


def test_whisper_cli_successfully_parses_result(monkeypatch, tmp_path: Path):
    class FakeProcess:
        returncode = 0

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    def fake_popen(command, **kwargs):
        output_dir = Path(command[command.index("--output_dir") + 1])
        audio = Path(command[1])
        (output_dir / f"{audio.stem}.json").write_text(
            '{"language":"en","segments":[{"start":0,"end":1,"text":" hello ","words":[{"word":" hello ","start":0.1,"end":0.5,"probability":0.9}]}]}',
            encoding="utf-8",
        )
        return FakeProcess()

    engine = WhisperCliEngine()
    monkeypatch.setattr(engine, "available", lambda: (True, "test"))
    monkeypatch.setattr(
        "media_transcriber.engines.whisper_cli.subprocess.Popen", fake_popen
    )
    progress = []
    result = engine.transcribe(
        tmp_path / "audio.wav",
        model="small",
        language=None,
        device="cpu",
        compute_type="auto",
        vad_filter=True,
        initial_prompt="terms",
        progress=lambda value, message: progress.append((value, message)),
        cancelled=lambda: False,
        duration_ms=1000,
    )
    assert result.model_id == "whisper-cli:small"
    assert result.segments[0].text == "hello"
    assert result.segments[0].words[0].confidence == 0.9
    assert progress[-1][0] == 0.92


def test_whisper_cli_reports_missing_command(monkeypatch):
    monkeypatch.setattr(
        "media_transcriber.engines.whisper_cli.shutil.which", lambda _: None
    )
    available, detail = WhisperCliEngine().available()
    assert available is False
    assert "Command not found" in detail
