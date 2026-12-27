import json

from media_transcriber.services.exports import (
    export_csv,
    export_json,
    export_markdown,
    export_srt,
    export_vtt,
    format_timestamp,
)


SESSION = {"id": "s1", "title": "Test session", "created_at": "now", "updated_at": "now"}
SEGMENTS = [
    {
        "source_name": "Lecture",
        "source_start_ms": 1234,
        "source_end_ms": 4567,
        "capture_start_ms": 617,
        "capture_end_ms": 2283.5,
        "speaker": "Speaker 1",
        "confidence": 0.95,
        "language": "en",
        "text": "Hello, world.",
    }
]


def test_timestamp_formats():
    assert format_timestamp(3_661_234) == "01:01:01,234"
    assert format_timestamp(3_661_234, separator=".") == "01:01:01.234"


def test_subtitle_exports_use_source_time():
    srt = export_srt(SEGMENTS)
    vtt = export_vtt(SEGMENTS)
    assert "00:00:01,234 --> 00:00:04,567" in srt
    assert "00:00:01.234 --> 00:00:04.567" in vtt
    assert "Speaker 1: Hello, world." in srt


def test_markdown_and_csv_include_provenance():
    markdown = export_markdown(SESSION, SEGMENTS)
    csv_text = export_csv(SEGMENTS)
    assert "# Test session" in markdown
    assert "## Lecture" in markdown
    assert "capture_start_ms" in csv_text
    assert "617" in csv_text


def test_json_export_is_valid():
    payload = json.loads(export_json(SESSION, SEGMENTS))
    assert payload["schema_version"] == 2
    assert payload["segments"][0]["text"] == "Hello, world."


def test_incomplete_exports_preserve_cue_syntax_and_provenance():
    completeness = {
        "coverage": 0.5,
        "is_complete": False,
        "sources": [{
            "source_name": "Lecture", "lineage_id": "lineage-1", "model_id": "demo",
            "completed_chunks": 1, "total_chunks": 2, "failed_chunks": 1,
            "cancelled_chunks": 0,
        }],
    }
    segments = [{**SEGMENTS[0], "lineage_id": "lineage-1", "chunk_id": "chunk-1", "is_partial": 1, "model_id": "demo"}]
    assert "INCOMPLETE TRANSCRIPT" in export_markdown(SESSION, segments, completeness=completeness)
    assert "INCOMPLETE TRANSCRIPT" in export_srt(segments, completeness=completeness)
    assert "NOTE INCOMPLETE TRANSCRIPT" in export_vtt(segments, completeness=completeness)
    assert "lineage_id" in export_csv(segments, completeness=completeness)
    payload = json.loads(export_json(SESSION, segments, completeness=completeness))
    assert payload["schema_version"] == 2
    assert payload["completeness"]["coverage"] == 0.5


def test_csv_neutralizes_spreadsheet_formulas():
    hostile = [
        {
            **SEGMENTS[0],
            "source_name": "  =HYPERLINK(\"https://example.invalid\")",
            "speaker": "+SUM(1,1)",
            "language": "@cmd",
            "text": "-2+3",
        }
    ]
    csv_text = export_csv(hostile)
    assert "'  =HYPERLINK" in csv_text
    assert "'+SUM" in csv_text
    assert "'@cmd" in csv_text
    assert "'-2+3" in csv_text


def test_subtitle_exports_collapse_user_line_breaks_inside_cues():
    multiline = [{**SEGMENTS[0], "text": "first line\n\nsecond line", "speaker": "A\nB"}]
    srt = export_srt(multiline)
    vtt = export_vtt(multiline)
    assert "A B: first line  second line" in srt
    assert "A B: first line  second line" in vtt
    assert "first line\n\nsecond line" not in srt
