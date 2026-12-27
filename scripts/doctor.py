from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from media_transcriber.config import Settings
from media_transcriber.engines import engine_registry
from media_transcriber.services.capture import CaptureManager


def command_version(command: str, args: list[str]) -> str | None:
    executable = shutil.which(command)
    if not executable:
        return None
    try:
        result = subprocess.run(
            [executable, *args], capture_output=True, text=True, timeout=10, check=False
        )
        if result.returncode != 0:
            return None
        text = (result.stdout or result.stderr).strip().splitlines()
        return text[0] if text else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def main() -> int:
    settings = Settings.load()
    settings.ensure_directories()
    engines = []
    for name, engine in engine_registry().items():
        available, detail = engine.available()
        engines.append({"name": name, "available": available, "detail": detail})
    capture = CaptureManager(settings)
    report = {
        "application": "Media Transcriber Workbench",
        "python": sys.version,
        "platform": platform.platform(),
        "workspace": str(settings.data_dir),
        "workspace_writable": os.access(settings.data_dir, os.W_OK),
        "ffmpeg": command_version(settings.ffmpeg_path, ["-version"]),
        "ffprobe": command_version(settings.ffprobe_path, ["-version"]),
        "gstreamer": command_version(settings.gst_launch_path, ["--version"]),
        "node": command_version("node", ["--version"]),
        "engines": engines,
        "capture": capture.capabilities(),
    }
    print(json.dumps(report, indent=2))
    failures = []
    if not report["workspace_writable"]:
        failures.append("workspace is not writable")
    if not report["ffmpeg"] or not report["ffprobe"]:
        failures.append("FFmpeg/FFprobe missing")
    if failures:
        print("\nCore problems: " + "; ".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
