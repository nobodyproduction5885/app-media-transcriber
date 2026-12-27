from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol


@dataclass(slots=True)
class WordResult:
    word: str
    start_ms: float
    end_ms: float
    confidence: float | None = None


@dataclass(slots=True)
class SegmentResult:
    start_ms: float
    end_ms: float
    text: str
    language: str | None = None
    confidence: float | None = None
    speaker: str | None = None
    words: list[WordResult] = field(default_factory=list)


@dataclass(slots=True)
class TranscriptionResult:
    segments: list[SegmentResult]
    language: str | None
    language_probability: float | None
    model_id: str
    duration_ms: float | None = None


class TranscriptionEngine(Protocol):
    name: str

    def available(self) -> tuple[bool, str]: ...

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
    ) -> TranscriptionResult: ...
