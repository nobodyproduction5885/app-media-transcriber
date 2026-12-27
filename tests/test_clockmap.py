from media_transcriber.services.clockmap import (
    ClockMap,
    build_atempo_chain,
    normalize_engine_segment,
)


def test_dual_clock_round_trip():
    mapping = ClockMap(capture_start_ms=1000, source_start_ms=5000, playback_rate=2)
    assert mapping.capture_to_source(6000) == 15000
    assert mapping.source_to_capture(15000) == 6000


def test_atempo_chain_bounds_each_factor():
    chain = build_atempo_chain(0.125)
    factors = [float(part.split("=")[1]) for part in chain.split(",")]
    assert factors == [0.5, 0.5, 0.5]
    assert all(0.5 <= factor <= 2 for factor in factors)


def test_atempo_chain_high_speed():
    chain = build_atempo_chain(8)
    assert chain == "atempo=2,atempo=2,atempo=2"


def test_normalized_audio_uses_source_clock():
    capture_start, capture_end, source_start, source_end = normalize_engine_segment(
        start_ms=20_000,
        end_ms=24_000,
        playback_rate=2,
        speed_was_normalized=True,
    )
    assert (capture_start, capture_end) == (10_000, 12_000)
    assert (source_start, source_end) == (20_000, 24_000)


def test_unmodified_capture_is_scaled_to_source_clock():
    capture_start, capture_end, source_start, source_end = normalize_engine_segment(
        start_ms=10_000,
        end_ms=12_000,
        playback_rate=2,
        speed_was_normalized=False,
    )
    assert (capture_start, capture_end) == (10_000, 12_000)
    assert (source_start, source_end) == (20_000, 24_000)
