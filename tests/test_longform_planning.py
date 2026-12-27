from __future__ import annotations

import pytest

from media_transcriber.chunking import (
    canonical_transcription_options,
    pipeline_fingerprint,
    plan_chunks,
    reconcile_completed_chunks,
)


def options(**overrides):
    value = {
        "engine": "demo",
        "model": "small",
        "language": "en",
        "playback_rate": 1.0,
        "normalize_speed": True,
        "diarize": False,
        "vad_filter": True,
        "compute_type": "auto",
        "device": "auto",
        "initial_prompt": None,
        "chunk_duration_seconds": 900,
        "chunk_overlap_seconds": 10,
        "max_chunk_attempts": 2,
    }
    value.update(overrides)
    return value


def word(token: str, start: float, end: float) -> dict:
    return {
        "word": token,
        "capture_start_ms": start,
        "capture_end_ms": end,
        "source_start_ms": start,
        "source_end_ms": end,
        "confidence": 0.9,
    }


def test_ten_hour_plan_has_exact_contiguous_coverage():
    chunks = plan_chunks(
        36_000_000,
        chunk_duration_ms=900_000,
        overlap_ms=10_000,
    )
    assert len(chunks) == 40
    assert chunks[0].core_start_ms == 0
    assert chunks[-1].core_end_ms == 36_000_000
    assert sum(item.core_duration_ms for item in chunks) == 36_000_000
    assert all(
        left.core_end_ms == right.core_start_ms
        for left, right in zip(chunks, chunks[1:])
    )
    assert chunks[1].decode_start_ms == 890_000
    assert chunks[-1].decode_end_ms == 36_000_000


@pytest.mark.parametrize(
    ("duration", "chunk", "overlap"),
    [(0, 1_000, 0), (1_000, 999, 0), (1_000, 1_000, -1), (10_000, 4_000, 2_000)],
)
def test_invalid_chunk_geometry_is_rejected(duration, chunk, overlap):
    with pytest.raises(ValueError):
        plan_chunks(duration, chunk_duration_ms=chunk, overlap_ms=overlap)


def test_pipeline_fingerprint_ignores_retry_policy_but_not_model():
    base = pipeline_fingerprint("source-sha", options(max_chunk_attempts=1))
    retry_changed = pipeline_fingerprint("source-sha", options(max_chunk_attempts=5))
    model_changed = pipeline_fingerprint("source-sha", options(model="medium"))
    assert base == retry_changed
    assert base != model_changed


def test_canonical_options_are_stable_and_apply_real_defaults():
    canonical = canonical_transcription_options({"model": "", "playback_rate": 2})
    assert canonical["engine"] == "demo"
    assert canonical["model"] == "small"
    assert canonical["playback_rate"] == 2.0
    assert canonical["normalize_speed"] is True
    assert canonical["vad_filter"] is True
    assert canonical["diarize"] is False
    assert canonical["chunk_duration_seconds"] == 900
    assert canonical["chunk_overlap_seconds"] == 10
    assert canonical["max_chunk_attempts"] == 2


def test_canonical_options_parse_boolean_strings_without_truthiness_surprises():
    canonical = canonical_transcription_options(
        {
            "normalize_speed": "false",
            "vad_filter": "0",
            "diarize": "yes",
        }
    )
    assert canonical["normalize_speed"] is False
    assert canonical["vad_filter"] is False
    assert canonical["diarize"] is True


@pytest.mark.parametrize(
    "invalid",
    [
        {"playback_rate": 0},
        {"chunk_duration_seconds": 0},
        {"chunk_duration_seconds": 10, "chunk_overlap_seconds": 5},
        {"chunk_overlap_seconds": -1},
        {"max_chunk_attempts": 0},
        {"max_chunk_attempts": 21},
        {"vad_filter": "maybe"},
    ],
)
def test_invalid_canonical_options_are_rejected(invalid):
    with pytest.raises(ValueError):
        canonical_transcription_options(invalid)


def test_reconciliation_assigns_overlap_words_to_one_core():
    chunks = [
        {
            "id": "c0",
            "chunk_index": 0,
            "status": "completed",
            "core_start_ms": 0,
            "core_end_ms": 10_000,
            "result": {
                "segments": [
                    {
                        "source_start_ms": 8_000,
                        "source_end_ms": 12_000,
                        "capture_start_ms": 8_000,
                        "capture_end_ms": 12_000,
                        "text": "alpha boundary beta",
                        "words": [
                            word("alpha", 8_000, 9_000),
                            word("boundary", 9_500, 10_500),
                            word("beta", 11_000, 12_000),
                        ],
                    }
                ]
            },
        },
        {
            "id": "c1",
            "chunk_index": 1,
            "status": "completed",
            "core_start_ms": 10_000,
            "core_end_ms": 20_000,
            "result": {
                "segments": [
                    {
                        "source_start_ms": 8_000,
                        "source_end_ms": 13_000,
                        "capture_start_ms": 8_000,
                        "capture_end_ms": 13_000,
                        "text": "alpha boundary beta gamma",
                        "words": [
                            word("alpha", 8_000, 9_000),
                            word("boundary", 9_500, 10_500),
                            word("beta", 11_000, 12_000),
                            word("gamma", 12_000, 13_000),
                        ],
                    }
                ]
            },
        },
    ]
    result = reconcile_completed_chunks(chunks)
    joined = " ".join(item["text"] for item in result)
    assert joined.split().count("alpha") == 1
    assert joined.split().count("boundary") == 1
    assert joined.split().count("beta") == 1
    assert joined.split().count("gamma") == 1
    assert [item["ordinal"] for item in result] == list(range(len(result)))
    assert all(
        left["source_end_ms"] <= right["source_start_ms"]
        for left, right in zip(result, result[1:])
    )
    assert all(
        left["capture_end_ms"] <= right["capture_start_ms"]
        for left, right in zip(result, result[1:])
    )


def test_reconciliation_clips_capture_overlap_when_source_time_is_already_contiguous():
    chunks = [
        {
            "id": "c0",
            "chunk_index": 0,
            "status": "completed",
            "core_start_ms": 0,
            "core_end_ms": 1_000,
            "result": {
                "segments": [
                    {
                        "source_start_ms": 0,
                        "source_end_ms": 1_000,
                        "capture_start_ms": 0,
                        "capture_end_ms": 1_000,
                        "text": "first",
                        "words": [],
                    }
                ]
            },
        },
        {
            "id": "c1",
            "chunk_index": 1,
            "status": "completed",
            "core_start_ms": 1_000,
            "core_end_ms": 2_000,
            "result": {
                "segments": [
                    {
                        "source_start_ms": 1_000,
                        "source_end_ms": 2_000,
                        "capture_start_ms": 900,
                        "capture_end_ms": 1_900,
                        "text": "second",
                        "words": [],
                    }
                ]
            },
        },
    ]
    result = reconcile_completed_chunks(chunks)
    assert len(result) == 2
    assert result[1]["source_start_ms"] == 1_000
    assert result[1]["capture_start_ms"] == 1_000


def test_progressive_reconciliation_leaves_future_boundary_unowned():
    chunks = [
        {
            "id": "first",
            "chunk_index": 0,
            "core_start_ms": 0,
            "core_end_ms": 1_000,
            "status": "completed",
            "result": {
                "segments": [
                    {
                        "source_start_ms": 900,
                        "source_end_ms": 1_100,
                        "capture_start_ms": 900,
                        "capture_end_ms": 1_100,
                        "text": "future",
                        "words": [word("future", 1_000, 1_000)],
                    }
                ]
            },
        },
        {
            "id": "second",
            "chunk_index": 1,
            "core_start_ms": 1_000,
            "core_end_ms": 2_000,
            "status": "pending",
            "result": {},
        },
    ]
    assert reconcile_completed_chunks(chunks) == []
