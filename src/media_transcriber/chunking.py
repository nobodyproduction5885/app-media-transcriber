from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping

PIPELINE_VERSION = "long-form-v1"


@dataclass(frozen=True, slots=True)
class ChunkPlan:
    index: int
    core_start_ms: int
    core_end_ms: int
    decode_start_ms: int
    decode_end_ms: int

    @property
    def core_duration_ms(self) -> int:
        return self.core_end_ms - self.core_start_ms

    @property
    def decode_duration_ms(self) -> int:
        return self.decode_end_ms - self.decode_start_ms

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


def plan_chunks(
    duration_ms: int,
    *,
    chunk_duration_ms: int,
    overlap_ms: int,
) -> list[ChunkPlan]:
    """Create contiguous ownership windows with overlapping decode context.

    Core windows partition the full source timeline exactly once. Decode windows
    extend each core window to provide ASR context. Reconciliation assigns output
    back to the core owner, so overlap never becomes duplicate transcript coverage.
    """

    duration_ms = int(duration_ms)
    chunk_duration_ms = int(chunk_duration_ms)
    overlap_ms = int(overlap_ms)
    if duration_ms <= 0:
        raise ValueError("Source duration must be greater than zero")
    if chunk_duration_ms < 1_000:
        raise ValueError("Chunk duration must be at least one second")
    if overlap_ms < 0:
        raise ValueError("Chunk overlap cannot be negative")
    if overlap_ms * 2 >= chunk_duration_ms:
        raise ValueError("Chunk overlap must be less than half the chunk duration")

    result: list[ChunkPlan] = []
    index = 0
    core_start = 0
    while core_start < duration_ms:
        core_end = min(duration_ms, core_start + chunk_duration_ms)
        result.append(
            ChunkPlan(
                index=index,
                core_start_ms=core_start,
                core_end_ms=core_end,
                decode_start_ms=max(0, core_start - overlap_ms),
                decode_end_ms=min(duration_ms, core_end + overlap_ms),
            )
        )
        index += 1
        core_start = core_end
    return result


def canonical_transcription_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """Return validated transcript-affecting options in a stable representation."""

    engine = str(options.get("engine") or "demo").strip() or "demo"
    model = str(options.get("model") or "small").strip() or "small"
    language_raw = options.get("language")
    prompt_raw = options.get("initial_prompt")
    playback_rate = float(
        1.0 if options.get("playback_rate") is None else options["playback_rate"]
    )
    chunk_duration = int(
        900
        if options.get("chunk_duration_seconds") is None
        else options["chunk_duration_seconds"]
    )
    overlap = int(
        10
        if options.get("chunk_overlap_seconds") is None
        else options["chunk_overlap_seconds"]
    )
    max_attempts = int(
        2
        if options.get("max_chunk_attempts") is None
        else options["max_chunk_attempts"]
    )

    if playback_rate <= 0:
        raise ValueError("playback_rate must be greater than zero")
    if chunk_duration < 1:
        raise ValueError("chunk_duration_seconds must be at least one")
    if overlap < 0:
        raise ValueError("chunk_overlap_seconds cannot be negative")
    if overlap * 2 >= chunk_duration:
        raise ValueError(
            "chunk_overlap_seconds must be less than half chunk_duration_seconds"
        )
    if not 1 <= max_attempts <= 20:
        raise ValueError("max_chunk_attempts must be between 1 and 20")

    return {
        "engine": engine,
        "model": model,
        "language": str(language_raw).strip() if language_raw else None,
        "playback_rate": round(playback_rate, 8),
        "normalize_speed": _boolean_option(options, "normalize_speed", True),
        "diarize": _boolean_option(options, "diarize", False),
        "vad_filter": _boolean_option(options, "vad_filter", True),
        "compute_type": str(options.get("compute_type") or "auto").strip() or "auto",
        "device": str(options.get("device") or "auto").strip() or "auto",
        "initial_prompt": str(prompt_raw).strip() if prompt_raw else None,
        "chunk_duration_seconds": chunk_duration,
        "chunk_overlap_seconds": overlap,
        "max_chunk_attempts": max_attempts,
    }


def _boolean_option(options: Mapping[str, Any], key: str, default: bool) -> bool:
    value = options.get(key)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
        raise ValueError(f"{key} must be a boolean")
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    raise ValueError(f"{key} must be a boolean")


def pipeline_fingerprint(source_fingerprint: str, options: Mapping[str, Any]) -> str:
    """Create a stable compatibility fingerprint for accepted transcript work.

    Retry policy is deliberately excluded: increasing or lowering the automatic
    retry ceiling does not change the transcript produced by a successful chunk.
    """

    compatible_options = canonical_transcription_options(options)
    compatible_options.pop("max_chunk_attempts", None)
    payload = {
        "pipeline_version": PIPELINE_VERSION,
        "source_fingerprint": source_fingerprint,
        "options": compatible_options,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def reconcile_completed_chunks(
    chunks: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Merge completed chunk results into one monotonic source transcript.

    Chunk core windows own output by segment/word midpoint. A token suffix/prefix
    comparison removes residual repeated boundary phrases when adjacent ASR calls
    segment the same overlap differently.
    """

    ordered = sorted(chunks, key=lambda item: int(item["chunk_index"]))
    accepted: list[dict[str, Any]] = []
    for position, chunk in enumerate(ordered):
        if chunk.get("status") != "completed":
            continue
        core_start = float(chunk["core_start_ms"])
        core_end = float(chunk["core_end_ms"])
        # The right edge belongs only to the final planned chunk. Pending or
        # failed later chunks still own their boundary, preventing progressive
        # output from changing ownership when those chunks eventually complete.
        is_final_chunk = position == len(ordered) - 1
        result = chunk.get("result") or {}
        for raw in result.get("segments") or []:
            segment = _owned_segment(
                raw,
                core_start=core_start,
                core_end=core_end,
                include_right_edge=is_final_chunk,
                chunk_id=str(chunk["id"]),
            )
            if segment is None:
                continue
            if accepted:
                segment = _trim_against_previous(accepted[-1], segment)
                if segment is None:
                    continue
            accepted.append(segment)

    for ordinal, segment in enumerate(accepted):
        segment["ordinal"] = ordinal
    return accepted


def _owned_segment(
    raw: Mapping[str, Any],
    *,
    core_start: float,
    core_end: float,
    include_right_edge: bool,
    chunk_id: str,
) -> dict[str, Any] | None:
    raw_source_start = float(raw.get("source_start_ms") or 0.0)
    raw_source_end = float(raw.get("source_end_ms") or raw_source_start)
    raw_capture_start = float(raw.get("capture_start_ms") or 0.0)
    raw_capture_end = float(raw.get("capture_end_ms") or raw_capture_start)

    def owns(midpoint: float) -> bool:
        return core_start <= midpoint < core_end or (
            include_right_edge and core_start <= midpoint <= core_end
        )

    raw_words = [dict(word) for word in raw.get("words") or []]
    words = []
    for word in raw_words:
        word_start = float(word.get("source_start_ms") or 0.0)
        word_end = float(word.get("source_end_ms") or word_start)
        if owns((word_start + word_end) / 2):
            words.append(word)

    if raw_words and not words:
        return None
    if not raw_words and not owns((raw_source_start + raw_source_end) / 2):
        return None

    if words:
        source_start = float(words[0]["source_start_ms"])
        source_end = float(words[-1]["source_end_ms"])
        capture_start = float(words[0]["capture_start_ms"])
        capture_end = float(words[-1]["capture_end_ms"])
        text = _join_word_tokens(words)
    else:
        source_start = max(raw_source_start, core_start)
        source_end = min(raw_source_end, core_end)
        if source_end <= source_start:
            return None
        capture_start, capture_end = _clip_capture_interval(
            raw_source_start=raw_source_start,
            raw_source_end=raw_source_end,
            raw_capture_start=raw_capture_start,
            raw_capture_end=raw_capture_end,
            clipped_source_start=source_start,
            clipped_source_end=source_end,
        )
        text = str(raw.get("text") or "").strip()

    if source_end <= source_start or not text:
        return None

    return {
        "id": raw.get("id"),
        "chunk_id": chunk_id,
        "capture_start_ms": capture_start,
        "capture_end_ms": max(capture_start, capture_end),
        "source_start_ms": source_start,
        "source_end_ms": source_end,
        "text": text,
        "speaker": raw.get("speaker"),
        "language": raw.get("language"),
        "confidence": raw.get("confidence"),
        "words": words,
        "provenance": {
            **(raw.get("provenance") or {}),
            "chunk_id": chunk_id,
            "core_start_ms": core_start,
            "core_end_ms": core_end,
        },
    }


def _clip_capture_interval(
    *,
    raw_source_start: float,
    raw_source_end: float,
    raw_capture_start: float,
    raw_capture_end: float,
    clipped_source_start: float,
    clipped_source_end: float,
) -> tuple[float, float]:
    source_span = raw_source_end - raw_source_start
    capture_span = raw_capture_end - raw_capture_start
    if source_span <= 0 or capture_span < 0:
        return raw_capture_start, max(raw_capture_start, raw_capture_end)
    start_ratio = (clipped_source_start - raw_source_start) / source_span
    end_ratio = (clipped_source_end - raw_source_start) / source_span
    return (
        raw_capture_start + capture_span * max(0.0, min(1.0, start_ratio)),
        raw_capture_start + capture_span * max(0.0, min(1.0, end_ratio)),
    )


def _trim_against_previous(
    previous: Mapping[str, Any], current: dict[str, Any]
) -> dict[str, Any] | None:
    previous_tokens = _tokens(str(previous.get("text") or ""))
    current_tokens = _tokens(str(current.get("text") or ""))
    overlap = _longest_overlap(previous_tokens, current_tokens)
    words = list(current.get("words") or [])
    if overlap and words and len(words) >= overlap:
        words = words[overlap:]
        if not words:
            return None
        current["words"] = words
        current["text"] = _join_word_tokens(words)
        current["source_start_ms"] = float(words[0]["source_start_ms"])
        current["capture_start_ms"] = float(words[0]["capture_start_ms"])
    elif overlap:
        original = str(current.get("text") or "").split()
        current["text"] = " ".join(original[overlap:]).strip()
        if not current["text"]:
            return None

    previous_source_end = float(previous.get("source_end_ms") or 0.0)
    previous_capture_end = float(previous.get("capture_end_ms") or 0.0)
    source_overlap = float(current["source_start_ms"]) < previous_source_end
    capture_overlap = float(current["capture_start_ms"]) < previous_capture_end
    if source_overlap or capture_overlap:
        words = [
            word
            for word in current.get("words") or []
            if float(word.get("source_end_ms") or 0.0) > previous_source_end
            and float(word.get("capture_end_ms") or 0.0) > previous_capture_end
        ]
        if words:
            current["words"] = words
            current["text"] = _join_word_tokens(words)
            current["source_start_ms"] = max(
                previous_source_end, float(words[0]["source_start_ms"])
            )
            current["capture_start_ms"] = max(
                previous_capture_end, float(words[0]["capture_start_ms"])
            )
        else:
            current["source_start_ms"] = max(
                previous_source_end, float(current["source_start_ms"])
            )
            current["capture_start_ms"] = max(
                previous_capture_end, float(current["capture_start_ms"])
            )
    if float(current["source_end_ms"]) <= float(current["source_start_ms"]):
        return None
    if float(current["capture_end_ms"]) <= float(current["capture_start_ms"]):
        return None
    return current


def _tokens(text: str) -> list[str]:
    return [
        re.sub(r"[^\w']+", "", token, flags=re.UNICODE).casefold()
        for token in text.split()
        if re.sub(r"[^\w']+", "", token, flags=re.UNICODE)
    ]


def _longest_overlap(previous: list[str], current: list[str], limit: int = 24) -> int:
    maximum = min(len(previous), len(current), limit)
    for count in range(maximum, 0, -1):
        if previous[-count:] == current[:count]:
            return count
    return 0


def _join_word_tokens(words: Iterable[Mapping[str, Any]]) -> str:
    tokens = [str(word.get("word") or "").strip() for word in words]
    text = " ".join(token for token in tokens if token)
    return re.sub(r"\s+([,.;:!?])", r"\1", text).strip()
