from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class SourceDurations:
    """The two clocks owned by a source, expressed in milliseconds."""

    capture_duration_ms: int
    source_duration_ms: int


def resolve_source_durations(
    source: Mapping[str, Any], *, playback_rate: float | None = None
) -> SourceDurations:
    """Return authoritative capture and source-media spans for a source.

    ``sources.duration_ms`` records elapsed capture/media-file time.  An
    accelerated capture can carry a durable original-media span in metadata;
    otherwise source time is derived from the effective playback rate.  Every
    long-form plan must use ``source_duration_ms`` while process timing remains
    measured against ``capture_duration_ms``.
    """

    capture_duration_ms = int(source.get("duration_ms") or 0)
    if capture_duration_ms <= 0:
        raise ValueError("Long-form transcription requires a positive capture duration")
    rate = float(
        playback_rate
        if playback_rate is not None
        else source.get("playback_rate") or 1.0
    )
    if rate <= 0:
        raise ValueError("playback_rate must be greater than zero")
    metadata = source.get("metadata") or {}
    stored_source_duration = metadata.get("source_duration_ms")
    source_duration_ms = int(stored_source_duration or 0)
    if source_duration_ms <= 0:
        source_duration_ms = round(capture_duration_ms * rate)
    if source_duration_ms <= 0:
        raise ValueError("Long-form transcription requires a positive source duration")
    return SourceDurations(
        capture_duration_ms=capture_duration_ms,
        source_duration_ms=source_duration_ms,
    )
