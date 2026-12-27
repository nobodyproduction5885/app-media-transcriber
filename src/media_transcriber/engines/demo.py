from __future__ import annotations

import re
from pathlib import Path
from typing import Callable

from .base import SegmentResult, TranscriptionResult, WordResult


class DemoEngine:
    name = "demo"

    def available(self) -> tuple[bool, str]:
        return True, "Built-in demonstration engine"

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
        progress(0.28, "Running demonstration transcription")
        if cancelled():
            raise InterruptedError("Transcription was cancelled")

        sidecar_candidates = [
            audio_path.with_suffix(".txt"),
            audio_path.parent / f"{audio_path.stem}.transcript.txt",
        ]
        text = ""
        for candidate in sidecar_candidates:
            if candidate.exists():
                text = candidate.read_text(encoding="utf-8", errors="replace").strip()
                break
        if not text:
            text = (
                "This is a demonstration transcript. Install the optional faster-whisper "
                "dependency and select the faster-whisper engine to perform real local "
                "speech recognition on the imported media."
            )

        sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]
        if not sentences:
            sentences = [text]
        total_duration = float(duration_ms or max(8_000, len(text) * 55))
        per_segment = total_duration / len(sentences)
        segments: list[SegmentResult] = []
        for index, sentence in enumerate(sentences):
            if cancelled():
                raise InterruptedError("Transcription was cancelled")
            start = index * per_segment
            end = min(total_duration, (index + 1) * per_segment)
            words = sentence.split()
            word_results = []
            for word_index, word in enumerate(words):
                word_start = start + (end - start) * word_index / max(1, len(words))
                word_end = start + (end - start) * (word_index + 1) / max(1, len(words))
                word_results.append(WordResult(word, word_start, word_end, 1.0))
            segments.append(
                SegmentResult(
                    start_ms=start,
                    end_ms=end,
                    text=sentence,
                    language=language or "en",
                    confidence=1.0,
                    words=word_results,
                )
            )
            progress(0.28 + 0.62 * (index + 1) / len(sentences), "Building demo segments")

        return TranscriptionResult(
            segments=segments,
            language=language or "en",
            language_probability=1.0,
            model_id="demo-engine-v1",
            duration_ms=total_duration,
        )
