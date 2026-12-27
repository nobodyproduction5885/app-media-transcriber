from __future__ import annotations

import os
import platform
import shutil
from dataclasses import dataclass
from pathlib import Path


def _default_data_dir() -> Path:
    override = os.getenv("MEDIA_TRANSCRIBER_WORKSPACE")
    if override:
        return Path(override).expanduser().resolve()

    if os.name == "nt":
        base = Path(os.getenv("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "MediaTranscriberWorkbench"

    xdg = os.getenv("XDG_DATA_HOME")
    if xdg:
        return Path(xdg) / "media-transcriber-workbench"
    return Path.home() / ".local" / "share" / "media-transcriber-workbench"


@dataclass(frozen=True, slots=True)
class Settings:
    data_dir: Path
    database_path: Path
    media_dir: Path
    cache_dir: Path
    exports_dir: Path
    host: str = "127.0.0.1"
    port: int = 8765
    max_upload_bytes: int = 20 * 1024 * 1024 * 1024
    ffmpeg_path: str = "ffmpeg"
    ffprobe_path: str = "ffprobe"
    gst_launch_path: str = "gst-launch-1.0"
    max_workers: int = 2

    @classmethod
    def load(cls) -> "Settings":
        data_dir = _default_data_dir()
        return cls(
            data_dir=data_dir,
            database_path=data_dir / "media-transcriber.sqlite3",
            media_dir=data_dir / "media",
            cache_dir=data_dir / "cache",
            exports_dir=data_dir / "exports",
            host=os.getenv("MEDIA_TRANSCRIBER_HOST", "127.0.0.1"),
            port=int(os.getenv("MEDIA_TRANSCRIBER_PORT", "8765")),
            max_upload_bytes=int(
                os.getenv("MEDIA_TRANSCRIBER_MAX_UPLOAD_BYTES", str(20 * 1024**3))
            ),
            ffmpeg_path=os.getenv("MEDIA_TRANSCRIBER_FFMPEG", "ffmpeg"),
            ffprobe_path=os.getenv("MEDIA_TRANSCRIBER_FFPROBE", "ffprobe"),
            gst_launch_path=os.getenv("MEDIA_TRANSCRIBER_GST_LAUNCH", "gst-launch-1.0"),
            max_workers=max(1, int(os.getenv("MEDIA_TRANSCRIBER_MAX_WORKERS", "2"))),
        )

    def ensure_directories(self) -> None:
        for directory in (
            self.data_dir,
            self.media_dir,
            self.cache_dir,
            self.exports_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def capabilities(self) -> dict[str, object]:
        return {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "ffmpeg": shutil.which(self.ffmpeg_path) is not None,
            "ffprobe": shutil.which(self.ffprobe_path) is not None,
            "gstreamer": shutil.which(self.gst_launch_path) is not None,
            "windows_process_loopback": os.name == "nt"
            and shutil.which(self.gst_launch_path) is not None,
            "data_dir": str(self.data_dir),
        }
