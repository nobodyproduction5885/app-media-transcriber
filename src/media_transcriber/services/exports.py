from __future__ import annotations

import csv
import io
import json
from typing import Any, Iterable


_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")


def format_timestamp(ms: float, *, separator: str = ",") -> str:
    total_ms = max(0, int(round(ms)))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{separator}{millis:03d}"


def export_txt(
    segments: Iterable[dict[str, Any]], *, completeness: dict[str, Any] | None = None
) -> str:
    body = (
        "\n\n".join(
            (_source_label(segment) + " " if completeness is not None else "") + segment["text"].strip()
            for segment in segments
            if segment["text"].strip()
        )
        + "\n"
    )
    return _incomplete_notice(completeness, style="plain") + body


def export_markdown(
    session: dict[str, Any], segments: list[dict[str, Any]], *, completeness: dict[str, Any] | None = None
) -> str:
    lines = [
        f"# {session['title']}",
        "",
        "_Exported from Media Transcriber Workbench._",
        "",
    ]
    notice = _incomplete_notice(completeness, style="markdown").rstrip()
    if notice:
        lines.extend([notice, ""])
    current_source = None
    for segment in segments:
        if segment.get("source_name") != current_source:
            current_source = segment.get("source_name")
            lines.extend([f"## {current_source}", ""])
        timestamp = format_timestamp(segment["source_start_ms"], separator=".")
        speaker = f" **{segment['speaker']}**" if segment.get("speaker") else ""
        text = " ".join(segment["text"].splitlines()).strip()
        lines.append(f"- `{timestamp}`{speaker} — {text}")
    lines.append("")
    return "\n".join(lines)


def export_srt(segments: list[dict[str, Any]], *, completeness: dict[str, Any] | None = None) -> str:
    blocks = []
    if completeness is not None:
        blocks.append("\n".join(["1", "00:00:00,000 --> 00:00:01,000", _notice_text(completeness)]))
    for index, segment in enumerate(segments, start=1 + len(blocks)):
        blocks.append(
            "\n".join(
                [
                    str(index),
                    f"{format_timestamp(segment['source_start_ms'])} --> {format_timestamp(segment['source_end_ms'])}",
                    (_source_label(segment) + " " if completeness is not None else "") + _speaker_text(segment),
                ]
            )
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def export_vtt(segments: list[dict[str, Any]], *, completeness: dict[str, Any] | None = None) -> str:
    blocks = ["WEBVTT", ""]
    if completeness is not None:
        blocks.extend([f"NOTE {_notice_text(completeness)}", ""])
    for segment in segments:
        blocks.extend(
            [
                f"{format_timestamp(segment['source_start_ms'], separator='.')} --> {format_timestamp(segment['source_end_ms'], separator='.')}",
                (_source_label(segment) + " " if completeness is not None else "") + _speaker_text(segment),
                "",
            ]
        )
    return "\n".join(blocks)


def export_json(
    session: dict[str, Any], segments: list[dict[str, Any]], *, completeness: dict[str, Any] | None = None
) -> str:
    payload = {
        "schema_version": 2,
        "session": {
            "id": session["id"],
            "title": session["title"],
            "created_at": session["created_at"],
            "updated_at": session["updated_at"],
        },
        "completeness": completeness or _default_completeness(),
        "segments": segments,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def _csv_safe(value: Any) -> Any:
    """Neutralize spreadsheet formulas while preserving ordinary CSV values."""
    if not isinstance(value, str):
        return value
    # Some spreadsheet applications ignore leading spaces before deciding
    # whether a cell is a formula, so inspect the first non-space character.
    candidate = value.lstrip(" ")
    if candidate.startswith(_FORMULA_PREFIXES):
        return "'" + value
    return value


def export_csv(segments: list[dict[str, Any]], *, completeness: dict[str, Any] | None = None) -> str:
    fields = ["record_type", "source", "source_id", "speaker", "source_start_ms", "source_end_ms",
              "capture_start_ms", "capture_end_ms", "confidence", "language", "lineage_id",
              "published_lineage_id", "chunk_id", "partial", "complete", "model_id", "text",
              "status", "publication_status", "duration_known", "source_duration_ms", "coverage",
              "recognition_complete", "recognition_coverage", "total_chunks", "completed_chunks",
              "pending_chunks", "running_chunks", "failed_chunks", "cancelled_chunks"]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()

    def write(row: dict[str, Any]) -> None:
        writer.writerow({key: _csv_safe(value) for key, value in row.items() if key in fields})

    sources = {item["source_id"]: item for item in (completeness or {}).get("sources", [])
               if item.get("source_id")}
    if completeness is not None:
        write({**completeness, "record_type": "session_status",
               "complete": completeness["is_complete"], "partial": completeness.get("is_partial", False)})
        for item in completeness.get("sources", []):
            write({**item, "record_type": "source_status", "source": item.get("source_name", ""),
                   "complete": item.get("is_complete", False), "partial": item.get("is_partial", False)})
    for segment in segments:
        evidence = sources.get(segment.get("source_id"), {})
        write({**evidence, **segment, "record_type": "segment",
               "source": segment.get("source_name", ""),
               "complete": bool(evidence.get("is_complete", False)),
               "partial": not bool(evidence.get("is_complete", False))})
    return stream.getvalue()


def render_export(
    export_format: str,
    *,
    session: dict[str, Any],
    segments: list[dict[str, Any]],
    completeness: dict[str, Any] | None = None,
) -> tuple[str, str, str]:
    normalized = export_format.lower()
    if normalized == "txt":
        return export_txt(segments, completeness=completeness), "text/plain; charset=utf-8", "txt"
    if normalized in {"md", "markdown"}:
        return export_markdown(session, segments, completeness=completeness), "text/markdown; charset=utf-8", "md"
    if normalized == "srt":
        return export_srt(segments, completeness=completeness), "application/x-subrip; charset=utf-8", "srt"
    if normalized == "vtt":
        return export_vtt(segments, completeness=completeness), "text/vtt; charset=utf-8", "vtt"
    if normalized == "json":
        return export_json(session, segments, completeness=completeness), "application/json; charset=utf-8", "json"
    if normalized == "csv":
        return export_csv(segments, completeness=completeness), "text/csv; charset=utf-8", "csv"
    raise ValueError(f"Unsupported export format: {export_format}")


def _speaker_text(segment: dict[str, Any]) -> str:
    speaker = " ".join(str(segment.get("speaker") or "").splitlines()).strip()
    text = " ".join(str(segment["text"]).splitlines()).strip()
    return f"{speaker}: {text}" if speaker else text


def _default_completeness() -> dict[str, Any]:
    return {"sources": [], "coverage": None, "duration_known": False,
            "is_complete": False, "is_partial": False}


def _is_incomplete(completeness: dict[str, Any] | None) -> bool:
    return bool(completeness) and not bool(completeness.get("is_complete"))


def _single_line(value: Any) -> str:
    return " ".join(str(value).splitlines()).replace("-->", "→")


def _source_label(segment: dict[str, Any]) -> str:
    return _single_line(
        f"[{segment.get('source_name', 'Source')} ({segment.get('source_id', 'unknown')}); "
        f"lineage {segment.get('lineage_id') or 'untracked'}; model {segment.get('model_id') or 'unknown'}]"
    )


def _notice_text(completeness: dict[str, Any] | None) -> str:
    if not completeness:
        return "INCOMPLETE TRANSCRIPT; coverage unknown"
    coverage = completeness.get("coverage")
    parts = ["COMPLETE TRANSCRIPT" if completeness.get("is_complete") else "INCOMPLETE TRANSCRIPT",
             f"coverage {coverage:.0%}" if coverage is not None else "coverage unknown"]
    for item in completeness.get("sources") or []:
        parts.append(
            f"{item.get('source_name') or item.get('source_id')} ({item.get('source_id', 'unknown')}): "
            f"{item.get('status', 'unknown')}, publication {item.get('publication_status', 'unknown')}, "
            f"duration {'known' if item.get('duration_known') else 'unknown'}, "
            f"{item.get('completed_chunks', 0)}/{item.get('total_chunks', 0)} chunks, "
            f"failed {item.get('failed_chunks', 0)}, cancelled {item.get('cancelled_chunks', 0)}, "
            f"lineage {item.get('lineage_id') or 'none'}, "
            f"visible lineage {item.get('published_lineage_id') or 'untracked'}, "
            f"model {item.get('model_id') or 'none'}"
        )
    return _single_line(" — ".join(parts))


def _incomplete_notice(completeness: dict[str, Any] | None, *, style: str) -> str:
    if completeness is None:
        return ""
    text = _notice_text(completeness)
    if style == "markdown":
        return f"> **{text}**\n"
    return f"{text}\n\n"
