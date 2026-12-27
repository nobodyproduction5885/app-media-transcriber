from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Callable

from .base import SegmentResult, TranscriptionResult, WordResult


class FasterWhisperEngine:
    name = "faster-whisper"

    def available(self) -> tuple[bool, str]:
        if importlib.util.find_spec("faster_whisper") is None:
            return False, "Install with: pip install -e .[ml]"
        return True, "Available"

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

        from faster_whisper import WhisperModel

        selected_device = "auto" if device == "auto" else device
        selected_compute = "default" if compute_type == "auto" else compute_type
        progress(0.22, f"Loading faster-whisper model {model}")
        whisper_model = WhisperModel(
            model,
            device=selected_device,
            compute_type=selected_compute,
        )
        progress(0.30, "Recognizing speech")
        generator, info = whisper_model.transcribe(
            str(audio_path),
            language=language,
            vad_filter=vad_filter,
            word_timestamps=True,
            initial_prompt=initial_prompt,
            condition_on_previous_text=True,
            beam_size=5,
        )
        results: list[SegmentResult] = []
        known_duration = float(duration_ms or 0)
        for segment in generator:
            if cancelled():
                raise InterruptedError("Transcription was cancelled")
            words = []
            probabilities = []
            for word in segment.words or []:
                probability = getattr(word, "probability", None)
                if probability is not None:
                    probabilities.append(float(probability))
                words.append(
                    WordResult(
                        word=word.word.strip(),
                        start_ms=float(word.start or segment.start) * 1000,
                        end_ms=float(word.end or segment.end) * 1000,
                        confidence=float(probability) if probability is not None else None,
                    )
                )
            confidence = (
                sum(probabilities) / len(probabilities)
                if probabilities
                else math.exp(float(segment.avg_logprob))
                if getattr(segment, "avg_logprob", None) is not None
                else None
            )
            results.append(
                SegmentResult(
                    start_ms=float(segment.start) * 1000,
                    end_ms=float(segment.end) * 1000,
                    text=segment.text.strip(),
                    language=getattr(info, "language", language),
                    confidence=confidence,
                    words=words,
                )
            )
            if known_duration > 0:
                ratio = min(1.0, float(segment.end) * 1000 / known_duration)
                progress(0.30 + 0.62 * ratio, f"Transcribed {ratio:.0%}")
            else:
                progress(min(0.90, 0.30 + len(results) * 0.01), f"Transcribed {len(results)} segments")

        return TranscriptionResult(
            segments=results,
            language=getattr(info, "language", language),
            language_probability=getattr(info, "language_probability", None),
            model_id=f"faster-whisper:{model}:{selected_device}:{selected_compute}",
            duration_ms=float(getattr(info, "duration", 0) or 0) * 1000 or known_duration or None,
        )
