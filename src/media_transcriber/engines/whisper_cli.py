from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

from .base import SegmentResult, TranscriptionResult, WordResult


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


class WhisperCliEngine:
    name = "whisper-cli"

    def _command(self) -> str:
        return os.getenv("MEDIA_TRANSCRIBER_WHISPER_CLI", "whisper")

    def available(self) -> tuple[bool, str]:
        command = self._command()
        if shutil.which(command) is None:
            return False, f"Command not found: {command}"
        return True, f"Using {command}"

    def transcribe(
        self,
        audio_path: Path,
        *,
        model: str,
        language: str | None,
        device: str,
        compute_type: str,
        vad_filter: bool,
        initial_prompt: str | None,
        progress: Callable[[float, str], None],
        cancelled: Callable[[], bool],
        duration_ms: int | None,
    ) -> TranscriptionResult:
        available, reason = self.available()
        if not available:
            raise RuntimeError(reason)
        progress(0.25, "Starting external Whisper CLI")
        with tempfile.TemporaryDirectory(
            prefix="media-transcriber-whisper-"
        ) as temp:
            output_dir = Path(temp)
            command = [
                self._command(),
                str(audio_path),
                "--model",
                model,
                "--output_dir",
                str(output_dir),
                "--output_format",
                "json",
                "--word_timestamps",
                "True",
                "--verbose",
                "False",
            ]
            if language:
                command.extend(["--language", language])
            if device != "auto":
                command.extend(["--device", device])
            if initial_prompt:
                command.extend(["--initial_prompt", initial_prompt])

            with tempfile.TemporaryFile(mode="w+b") as stdout_stream, tempfile.TemporaryFile(
                mode="w+b"
            ) as stderr_stream:
                process = subprocess.Popen(
                    command,
                    stdout=stdout_stream,
                    stderr=stderr_stream,
                )
                while process.poll() is None:
                    if cancelled():
                        _terminate_and_reap(process)
                        raise InterruptedError("Transcription was cancelled")
                    try:
                        process.wait(timeout=0.2)
                    except subprocess.TimeoutExpired:
                        progress(0.55, "External Whisper CLI is processing")
                process.wait()
                stdout_stream.seek(0)
                stderr_stream.seek(0)
                stdout = stdout_stream.read().decode("utf-8", errors="replace")
                stderr = stderr_stream.read().decode("utf-8", errors="replace")
            if process.returncode != 0:
                raise RuntimeError(
                    stderr.strip() or stdout.strip() or "Whisper CLI failed"
                )
            output_path = output_dir / f"{audio_path.stem}.json"
            if not output_path.exists():
                candidates = list(output_dir.glob("*.json"))
                if not candidates:
                    raise RuntimeError("Whisper CLI completed without a JSON result")
                output_path = candidates[0]
            try:
                payload = json.loads(output_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError("Whisper CLI returned an unreadable JSON result") from exc
            if not isinstance(payload, dict):
                raise RuntimeError("Whisper CLI returned an unexpected JSON result")

        segments = []
        for raw in payload.get("segments", []):
            if not isinstance(raw, dict):
                continue
            words = [
                WordResult(
                    word=str(word.get("word", "")).strip(),
                    start_ms=float(word.get("start", raw.get("start", 0))) * 1000,
                    end_ms=float(word.get("end", raw.get("end", 0))) * 1000,
                    confidence=word.get("probability"),
                )
                for word in raw.get("words", [])
                if isinstance(word, dict)
            ]
            segments.append(
                SegmentResult(
                    start_ms=float(raw.get("start", 0)) * 1000,
                    end_ms=float(raw.get("end", 0)) * 1000,
                    text=str(raw.get("text", "")).strip(),
                    language=payload.get("language") or language,
                    confidence=None,
                    words=words,
                )
            )
        progress(0.92, "External transcript parsed")
        return TranscriptionResult(
            segments=segments,
            language=payload.get("language") or language,
            language_probability=None,
            model_id=f"whisper-cli:{model}",
            duration_ms=duration_ms,
        )
