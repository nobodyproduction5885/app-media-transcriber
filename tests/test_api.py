from __future__ import annotations

import io
import time
import wave
from pathlib import Path


def make_wav(seconds: float = 0.25, rate: int = 16_000, channels: int = 1) -> bytes:
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"\x00\x00" * int(seconds * rate) * channels)
    return stream.getvalue()


def test_health_and_seeded_workspace(client):
    assert client.get("/api/health").json()["status"] == "ok"
    sessions = client.get("/api/sessions").json()
    assert len(sessions) == 1
    transcript = client.get(f"/api/sessions/{sessions[0]['id']}/transcript").json()
    assert len(transcript["segments"]) == 9


def test_import_and_demo_transcription(client):
    session_id = client.get("/api/sessions").json()[0]["id"]
    response = client.post(
        f"/api/sessions/{session_id}/sources/upload",
        files={"file": ("silence.wav", make_wav(), "audio/wav")},
    )
    assert response.status_code == 201, response.text
    source = response.json()
    job = client.post(
        f"/api/sources/{source['id']}/transcribe",
        json={"engine": "demo", "model": "small", "playback_rate": 1},
    ).json()
    deadline = time.time() + 5
    while time.time() < deadline:
        current = client.get(f"/api/jobs/{job['id']}").json()
        if current["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)
    assert current["status"] == "completed", current
    transcript = client.get(
        f"/api/sessions/{session_id}/transcript", params={"source_id": source["id"]}
    ).json()
    assert transcript["segments"]


def test_demo_transcription_uses_lineage_api_and_progressive_projection(client):
    session_id = client.get("/api/sessions").json()[0]["id"]
    source = client.get(f"/api/sessions/{session_id}/sources").json()[0]
    response = client.post(
        f"/api/sources/{source['id']}/transcribe",
        json={"engine": "demo", "model": "demo-longform", "chunk_duration_seconds": 30,
              "chunk_overlap_seconds": 5, "max_chunk_attempts": 2},
    )
    assert response.status_code == 202, response.text
    job_id = response.json()["id"]
    for _ in range(100):
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.02)
    assert job["status"] == "completed", job
    lineage_id = job["result"]["lineage_id"]
    lineage = client.get(f"/api/transcription-lineages/{lineage_id}")
    assert lineage.status_code == 200
    assert lineage.json()["is_complete"] is True
    chunks = client.get(f"/api/transcription-lineages/{lineage_id}/chunks")
    assert chunks.status_code == 200
    assert len(chunks.json()) >= 1
    assert client.get(f"/api/sources/{source['id']}/transcription-lineages").json()[0]["id"] == lineage_id


def test_accelerated_source_plans_source_media_duration_and_exposes_completeness(client):
    session = client.get("/api/sessions").json()[0]
    source = client.get(f"/api/sessions/{session['id']}/sources").json()[0]
    job = client.post(
        f"/api/sources/{source['id']}/transcribe",
        json={"engine": "demo", "model": "accelerated", "playback_rate": 2,
              "chunk_duration_seconds": 30, "chunk_overlap_seconds": 5},
    ).json()
    deadline = time.time() + 5
    while time.time() < deadline:
        current = client.get(f"/api/jobs/{job['id']}").json()
        if current["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.02)
    assert current["status"] == "completed", current
    assert current["result"]["capture_duration_seconds"] == 92.5
    assert current["result"]["source_duration_seconds"] == 185
    chunks = client.get(f"/api/transcription-lineages/{current['result']['lineage_id']}/chunks").json()
    assert len(chunks) == 7
    transcript = client.get(f"/api/sessions/{session['id']}/transcript", params={"source_id": source["id"]}).json()
    assert transcript["completeness"]["sources"][0]["is_complete"] is True


def test_untranscribed_source_export_declares_incomplete_session(client):
    session_id = client.get("/api/sessions").json()[0]["id"]
    transcript = client.get(f"/api/sessions/{session_id}/transcript").json()
    assert transcript["completeness"]["is_complete"] is False
    assert transcript["completeness"]["sources"][0]["status"] == "untranscribed"
    exported = client.get(f"/api/sessions/{session_id}/export", params={"format": "json"})
    assert exported.status_code == 200
    assert exported.json()["schema_version"] == 2
    assert exported.json()["completeness"]["is_complete"] is False


def test_edit_search_and_exports(client):
    session_id = client.get("/api/sessions").json()[0]["id"]
    segment = client.get(f"/api/sessions/{session_id}/transcript").json()["segments"][0]
    updated = client.patch(
        f"/api/segments/{segment['id']}",
        json={"text": "Distinctive searchable phrase", "speaker": "Narrator"},
    )
    assert updated.status_code == 200
    results = client.get(
        f"/api/sessions/{session_id}/search", params={"q": "distinctive"}
    ).json()["results"]
    assert results[0]["speaker"] == "Narrator"
    for format_name in ("txt", "md", "json", "srt", "vtt", "csv"):
        response = client.get(
            f"/api/sessions/{session_id}/export", params={"format": format_name}
        )
        assert response.status_code == 200
        assert "attachment" in response.headers["content-disposition"]


def test_split_multichannel_source(client):
    session_id = client.get("/api/sessions").json()[0]["id"]
    response = client.post(
        f"/api/sessions/{session_id}/sources/upload",
        files={"file": ("stereo.wav", make_wav(channels=2), "audio/wav")},
    )
    assert response.status_code == 201, response.text
    source = response.json()
    assert source["channels"] == 2

    split = client.post(f"/api/sources/{source['id']}/split-channels")
    assert split.status_code == 201, split.text
    payload = split.json()
    assert payload["channel_count"] == 2
    assert payload["created_count"] == 2
    assert [item["kind"] for item in payload["sources"]] == [
        "derived_channel",
        "derived_channel",
    ]
    assert all(item["channels"] == 1 for item in payload["sources"])

    repeated = client.post(f"/api/sources/{source['id']}/split-channels").json()
    assert repeated["created_count"] == 0
    assert len(repeated["sources"]) == 2


def test_accelerated_job_reports_capture_and_source_clocks(client):
    session = client.get("/api/sessions").json()[0]
    source = client.get(f"/api/sessions/{session['id']}").json()["sources"][0]
    assert source["playback_rate"] == 2
    assert source["duration_ms"] == 92_500

    job = client.post(
        f"/api/sources/{source['id']}/transcribe",
        json={"engine": "demo", "model": "small", "playback_rate": 2},
    ).json()
    deadline = time.time() + 5
    while time.time() < deadline:
        current = client.get(f"/api/jobs/{job['id']}").json()
        if current["status"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.05)
    assert current["status"] == "completed", current
    result = current["result"]
    assert result["capture_duration_seconds"] == 92.5
    assert result["source_duration_seconds"] == 185.0
    assert result["real_time_factor"] == result["source_real_time_factor"]


def test_capture_mode_cannot_be_a_derived_channel(client):
    session_id = client.get("/api/sessions").json()[0]["id"]
    response = client.post(
        "/api/capture/start",
        json={
            "session_id": session_id,
            "name": "Invalid mode",
            "mode": "derived_channel",
            "playback_rate": 1,
        },
    )
    assert response.status_code == 422


def test_blank_names_and_unsupported_options_fail_closed(client):
    blank = client.post("/api/sessions", json={"title": "   "})
    assert blank.status_code == 422

    session = client.get("/api/sessions").json()[0]
    source = client.get(f"/api/sessions/{session['id']}").json()["sources"][0]
    diarize = client.post(
        f"/api/sources/{source['id']}/transcribe",
        json={"engine": "demo", "diarize": True},
    )
    assert diarize.status_code == 422
    assert "not implemented" in diarize.json()["detail"]

    non_tree = client.post(
        "/api/capture/start",
        json={
            "session_id": session["id"],
            "name": "Unsupported process mode",
            "mode": "application",
            "process_id": 1234,
            "include_process_tree": False,
        },
    )
    assert non_tree.status_code == 422
    assert "process trees only" in non_tree.json()["detail"]


def test_active_job_blocks_source_and_session_deletion(client):
    repository = client.app.state.repository
    session = client.get("/api/sessions").json()[0]
    source = client.get(f"/api/sessions/{session['id']}").json()["sources"][0]
    job = repository.create_job(
        session_id=session["id"],
        source_id=source["id"],
        job_type="transcribe",
        engine="demo",
        options={},
    )
    source_delete = client.delete(f"/api/sources/{source['id']}")
    session_delete = client.delete(f"/api/sessions/{session['id']}")
    assert source_delete.status_code == 409
    assert session_delete.status_code == 409
    repository.update_job(job["id"], status="cancelled", finished=True)


def test_deleting_multichannel_parent_removes_derived_rows_and_files(client):
    session_id = client.get("/api/sessions").json()[0]["id"]
    upload = client.post(
        f"/api/sessions/{session_id}/sources/upload",
        files={"file": ("stereo.wav", make_wav(channels=2), "audio/wav")},
    )
    parent = upload.json()
    split = client.post(f"/api/sources/{parent['id']}/split-channels").json()
    child_ids = [item["id"] for item in split["sources"]]
    child_paths = [item["stored_path"] for item in split["sources"]]

    response = client.delete(f"/api/sources/{parent['id']}")
    assert response.status_code == 204, response.text
    assert client.get(f"/api/sources/{parent['id']}").status_code == 404
    for child_id in child_ids:
        assert client.get(f"/api/sources/{child_id}").status_code == 404
    from pathlib import Path

    assert all(not Path(path).exists() for path in child_paths)


def test_second_transcription_request_returns_conflict(client):
    repository = client.app.state.repository
    session = client.get("/api/sessions").json()[0]
    source = client.get(f"/api/sessions/{session['id']}").json()["sources"][0]
    active = repository.create_job(
        session_id=session["id"],
        source_id=source["id"],
        job_type="transcribe",
        engine="demo",
        options={},
    )
    response = client.post(
        f"/api/sources/{source['id']}/transcribe",
        json={"engine": "demo", "model": "small"},
    )
    assert response.status_code == 409
    assert active["id"] in response.json()["detail"]
    repository.update_job(active["id"], status="cancelled", finished=True)


def test_session_crud_capabilities_and_demo_peaks(client):
    capabilities = client.get("/api/capabilities")
    assert capabilities.status_code == 200
    assert "demo" in {item["name"] for item in capabilities.json()["engines"]}

    created = client.post("/api/sessions", json={"title": "  New session  "})
    assert created.status_code == 201
    session = created.json()
    assert session["title"] == "New session"

    updated = client.patch(
        f"/api/sessions/{session['id']}", json={"title": "Renamed"}
    )
    assert updated.json()["title"] == "Renamed"
    assert client.get(f"/api/sessions/{session['id']}/sources").json() == []

    demo_session = client.get("/api/sessions").json()[-1]
    demo_source = client.get(f"/api/sessions/{demo_session['id']}").json()["sources"][0]
    peaks = client.get(f"/api/sources/{demo_source['id']}/peaks", params={"points": 64})
    assert peaks.status_code == 200
    assert len(peaks.json()["points"]) == 64

    assert client.delete(f"/api/sessions/{session['id']}").status_code == 204
    assert client.get(f"/api/sessions/{session['id']}").status_code == 404


def test_uploaded_media_can_be_streamed_and_mono_split_is_rejected(client):
    session_id = client.get("/api/sessions").json()[0]["id"]
    upload = client.post(
        f"/api/sessions/{session_id}/sources/upload",
        files={"file": ("one channel.wav", make_wav(), "audio/wav")},
    )
    assert upload.status_code == 201
    source = upload.json()
    streamed = client.get(f"/api/sources/{source['id']}/media")
    assert streamed.status_code == 200
    assert streamed.content.startswith(b"RIFF")
    split = client.post(f"/api/sources/{source['id']}/split-channels")
    assert split.status_code == 422
    assert "not multichannel" in split.json()["detail"]


def test_capture_discovery_and_platform_failure_are_explicit(client):
    processes = client.get("/api/capture/processes")
    devices = client.get("/api/capture/devices")
    assert processes.status_code == 200
    assert devices.status_code == 200

    session_id = client.get("/api/sessions").json()[0]["id"]
    before_ids = {
        item["id"] for item in client.get(f"/api/sessions/{session_id}/sources").json()
    }
    response = client.post(
        "/api/capture/start",
        json={
            "session_id": session_id,
            "name": "System mix",
            "mode": "system_mix",
        },
    )
    if response.status_code == 422:
        assert "Windows" in response.json()["detail"] or "GStreamer" in response.json()["detail"]
        after_sources = client.get(
            f"/api/sessions/{session_id}/sources"
        ).json()
        after_ids = {item["id"] for item in after_sources}
        assert before_ids.issubset(after_ids)
        retained = [item for item in after_sources if item["id"] not in before_ids]
        # Missing capability removes its unstarted row; a worker that already
        # wrote partial media must instead preserve the errored source.
        assert not retained or (
            len(retained) == 1
            and retained[0]["status"] == "error"
            and Path(retained[0]["stored_path"]).is_file()
        )
    else:
        # A Windows/GStreamer CI environment may legitimately start capture.
        source_id = response.json()["id"]
        stopped = client.post(f"/api/capture/{source_id}/stop")
        assert stopped.status_code in {200, 422}


def test_terminal_job_cancel_is_idempotent(client):
    repository = client.app.state.repository
    session = client.get("/api/sessions").json()[0]
    source = client.get(f"/api/sessions/{session['id']}").json()["sources"][0]
    job = repository.create_job(
        session_id=session["id"],
        source_id=source["id"],
        job_type="transcribe",
        engine="demo",
        options={},
    )
    terminal = repository.update_job(job["id"], status="completed", finished=True)
    response = client.post(f"/api/jobs/{job['id']}/cancel")
    assert response.status_code == 200
    assert response.json()["status"] == terminal["status"]


def test_upload_with_blank_stem_uses_safe_display_name(client):
    session_id = client.get("/api/sessions").json()[0]["id"]
    response = client.post(
        f"/api/sessions/{session_id}/sources/upload",
        files={"file": ("   .wav", make_wav(), "audio/wav")},
    )
    assert response.status_code == 201, response.text
    assert response.json()["name"] == "media"
