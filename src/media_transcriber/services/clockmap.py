from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ClockMap:
    capture_start_ms: float = 0.0
    source_start_ms: float = 0.0
    playback_rate: float = 1.0

    def capture_to_source(self, capture_ms: float) -> float:
        return self.source_start_ms + (
            capture_ms - self.capture_start_ms
        ) * self.playback_rate

    def source_to_capture(self, source_ms: float) -> float:
        return self.capture_start_ms + (
            source_ms - self.source_start_ms
        ) / self.playback_rate


def build_atempo_chain(tempo: float) -> str:
    """Build an FFmpeg atempo chain with each factor in the high-quality 0.5..2 range."""
    if tempo <= 0:
        raise ValueError("Tempo must be greater than zero")
    factors: list[float] = []
    remaining = float(tempo)
    while remaining < 0.5 - 1e-9:
        factors.append(0.5)
        remaining /= 0.5
    while remaining > 2.0 + 1e-9:
        factors.append(2.0)
        remaining /= 2.0
    if abs(remaining - 1.0) > 1e-9 or not factors:
        factors.append(remaining)
    return ",".join(f"atempo={factor:.8g}" for factor in factors)


def normalize_engine_segment(
    *,
    start_ms: float,
    end_ms: float,
    playback_rate: float,
    speed_was_normalized: bool,
) -> tuple[float, float, float, float]:
    """Return capture_start, capture_end, source_start, source_end.

    When accelerated capture is inverse-tempo normalized before ASR, engine timestamps
    already use the original source timeline. Otherwise they use capture time and must
    be scaled by the playback rate.
    """
    if speed_was_normalized:
        source_start, source_end = start_ms, end_ms
        capture_start = start_ms / playback_rate
        capture_end = end_ms / playback_rate
    else:
        capture_start, capture_end = start_ms, end_ms
        source_start = start_ms * playback_rate
        source_end = end_ms * playback_rate
    return capture_start, capture_end, source_start, source_end
