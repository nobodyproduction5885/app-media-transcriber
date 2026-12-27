from dataclasses import replace
import os
from pathlib import Path

import pytest

from media_transcriber.app import create_app
from media_transcriber.config import Settings
from media_transcriber.services.capture import CaptureManager


def test_non_loopback_server_is_rejected(settings):
    with pytest.raises(ValueError, match="loopback-only"):
        create_app(replace(settings, host="0.0.0.0"), seed_demo=False)


def test_gstreamer_launcher_environment_override(monkeypatch, tmp_path):
    launcher = tmp_path / "contained gstreamer" / "bin" / "gst-launch-1.0.exe"
    monkeypatch.setenv("MEDIA_TRANSCRIBER_GST_LAUNCH", str(launcher))
    assert Settings.load().gst_launch_path == str(launcher)


def test_absolute_gstreamer_launcher_discovers_sibling_tools(settings, tmp_path):
    suffix = ".exe" if os.name == "nt" else ""
    bin_dir = tmp_path / "contained gstreamer" / "bin"
    bin_dir.mkdir(parents=True)
    launcher = bin_dir / f"gst-launch-1.0{suffix}"
    inspector = bin_dir / f"gst-inspect-1.0{suffix}"
    monitor = bin_dir / f"gst-device-monitor-1.0{suffix}"
    for path in (launcher, inspector, monitor):
        path.write_text("acceptance stub", encoding="utf-8")
        path.chmod(0o755)

    manager = CaptureManager(replace(settings, gst_launch_path=str(launcher)))
    assert Path(manager.gstreamer_tool("gst-inspect-1.0")).resolve() == inspector.resolve()
    assert Path(manager.gstreamer_tool("gst-device-monitor-1.0")).resolve() == monitor.resolve()
