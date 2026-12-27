from __future__ import annotations

import csv
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..config import Settings
from .media import MediaError, ffprobe


class CaptureError(RuntimeError):
    pass


@dataclass(slots=True)
class ActiveCapture:
    capture_id: str
    process: subprocess.Popen[Any]
    output_path: Path
    command: list[str]
    stderr_path: Path
    source_mode: str = "application"
    started_monotonic: float = field(default_factory=time.monotonic)
    stop_requested_monotonic: float | None = None
    ended_monotonic: float | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    target: Any = None
    # Numeric/boolean process-stop facts only; never raw command lines or logs.
    stop_outcome: dict[str, Any] = field(default_factory=dict)


class _WindowsProcessWitness:
    """Own a synchronization handle, so PID reuse cannot hide target exit."""

    def __init__(self, pid: int):
        import ctypes
        from ctypes import wintypes

        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        self.api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.api.OpenProcess.restype = wintypes.HANDLE
        self.api.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        self.api.WaitForSingleObject.restype = wintypes.DWORD
        self.api.CloseHandle.argtypes = [wintypes.HANDLE]
        self.api.CloseHandle.restype = wintypes.BOOL
        self.handle = self.api.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE only
        if not self.handle:
            raise CaptureError("Selected process is unavailable or cannot be observed")

    def running(self) -> bool:
        return self.api.WaitForSingleObject(self.handle, 0) == 258  # WAIT_TIMEOUT

    def close(self) -> None:
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None


class CaptureManager:
    """GStreamer-backed Windows process/device capture controller.

    GStreamer's wasapi2src exposes Windows process-loopback capture. The
    application keeps this adapter isolated so a direct native helper can
    replace it without changing the API or persisted source model.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self._captures: dict[str, ActiveCapture] = {}
        self._lock = threading.RLock()
        self._closed = False
        self._spawned_count = 0
        self._reaped_count = 0
        self._capabilities: dict[str, Any] | None = None

    def gstreamer_tool(self, name: str) -> str | None:
        launch = shutil.which(self.settings.gst_launch_path)
        if launch:
            sibling = Path(launch).with_name(name + (".exe" if os.name == "nt" else ""))
            if sibling.is_file():
                return str(sibling)
        return shutil.which(name)

    def capabilities(self) -> dict[str, Any]:
        if self._capabilities is not None:
            return dict(self._capabilities)
        gst = shutil.which(self.settings.gst_launch_path)
        inspector = self.gstreamer_tool("gst-inspect-1.0")
        plugin = False
        process_properties = False
        diagnostic = "GStreamer launch/inspect binaries are unavailable"
        if gst and inspector:
            try:
                result = subprocess.run(
                    [inspector, "wasapi2src"], capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=10, check=False,
                )
                plugin = result.returncode == 0
                process_properties = plugin and all(name in result.stdout for name in (
                    "loopback-target-pid", "include-process-tree", "exclude-process-tree",
                ))
                diagnostic = "available" if plugin else "GStreamer wasapi2src plugin is unavailable"
            except (OSError, subprocess.TimeoutExpired):
                diagnostic = "GStreamer wasapi2src inspection failed or timed out"
        build_ok = os.name == "nt" and sys.getwindowsversion().build >= 20348
        self._capabilities = {
            "supported_platform": os.name == "nt",
            "gstreamer_available": gst is not None,
            "gstreamer_path": gst,
            "wasapi2src_available": plugin,
            "process_loopback": build_ok and plugin and process_properties,
            "device_capture": os.name == "nt" and plugin,
            "native_channel_preservation": True,
            "implementation": "gstreamer-wasapi2src",
            "diagnostic": diagnostic,
        }
        return dict(self._capabilities)

    def list_processes(self) -> list[dict[str, Any]]:
        if os.name == "nt":
            command = [
                "powershell",
                "-NoProfile",
                "-Command",
                "Get-Process | Where-Object {$_.MainWindowTitle -ne ''} | Select-Object Id,ProcessName,MainWindowTitle | ConvertTo-Csv -NoTypeInformation",
            ]
            try:
                result = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    encoding="utf-8-sig",
                    errors="replace",
                    timeout=10,
                    check=True,
                )
                return [
                    {
                        "pid": int(row["Id"]),
                        "name": row["ProcessName"],
                        "title": row["MainWindowTitle"],
                    }
                    for row in csv.DictReader(result.stdout.splitlines())
                ]
            except Exception:
                return []

        try:
            result = subprocess.run(
                ["ps", "-eo", "pid=,comm=,args="],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
            rows = []
            for line in result.stdout.splitlines():
                parts = line.strip().split(None, 2)
                if len(parts) >= 2:
                    rows.append(
                        {
                            "pid": int(parts[0]),
                            "name": parts[1],
                            "title": parts[2] if len(parts) > 2 else parts[1],
                        }
                    )
            return rows[:500]
        except Exception:
            return []

    def list_devices(self, *, strict: bool = False) -> list[dict[str, Any]]:
        """List endpoints; acceptance must distinguish enumeration failure from none."""
        monitor = self.gstreamer_tool("gst-device-monitor-1.0")
        if not monitor:
            if strict:
                raise CaptureError("GStreamer device monitor is unavailable")
            return []
        try:
            result = subprocess.run(
                [monitor, "Audio"], capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=15, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            if strict:
                raise CaptureError("GStreamer device enumeration failed or timed out") from exc
            return []
        if result.returncode != 0:
            if strict:
                raise CaptureError("GStreamer device enumeration returned an error")
            return []
        return self._parse_device_monitor_output(result.stdout)

    @staticmethod
    def _parse_device_monitor_output(output: str) -> list[dict[str, Any]]:
        """Parse both human fields and `device.* = value` property lines."""
        devices: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None

        def commit() -> None:
            nonlocal current
            if current and current.get("name"):
                devices.append(current)
            current = None

        for raw_line in output.splitlines():
            line = raw_line.strip()
            if line.startswith("Device found"):
                commit()
                current = {}
                continue
            if current is None or not line:
                continue
            if line.startswith("gst-launch-1.0"):
                match = re.search(
                    r"\bdevice=(?:\"([^\"]+)\"|'([^']+)'|([^\s!]+))", line
                )
                if match:
                    current["launch_device"] = next(
                        value for value in match.groups() if value is not None
                    )
                continue
            if "=" in line:
                key, value = (part.strip() for part in line.split("=", 1))
                normalized = key.lower().replace(" ", "_")
                if normalized.startswith("device."):
                    current[normalized] = value.strip().strip('"').strip("'")
                continue
            if ":" in line:
                key, value = (part.strip() for part in line.split(":", 1))
                normalized = key.lower().replace(" ", "_")
                if normalized in {"name", "class", "device", "device_id"}:
                    current[normalized] = value.strip().strip('"').strip("'")
        commit()

        normalized_devices: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str]] = set()
        for index, item in enumerate(devices):
            device_id = (
                item.get("launch_device")
                or item.get("device.path")
                or item.get("device.id")
                or item.get("device_id")
                or item.get("device")
                or ""
            )
            name = item.get("name", f"Audio device {index + 1}")
            device_class = item.get("class", "Audio")
            key = (str(device_id), str(name), str(device_class))
            if key in seen:
                continue
            seen.add(key)
            normalized_devices.append(
                {
                    "id": device_id,
                    "name": name,
                    "class": device_class,
                    "raw": item,
                }
            )
        return normalized_devices

    def start_process_capture(
        self,
        *,
        capture_id: str,
        process_id: int,
        output_path: Path,
        exclude_process: bool = False,
    ) -> ActiveCapture:
        self._require_windows_gstreamer("Per-application capture")
        if not self.capabilities()["process_loopback"]:
            raise CaptureError("Process loopback requires Windows build 20348+ and GStreamer wasapi2src process-tree properties")
        if process_id <= 0:
            raise CaptureError("A positive process ID is required")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "exclude-process-tree" if exclude_process else "include-process-tree"
        command = self._pipeline_command(
            [
                "wasapi2src",
                "loopback=true",
                f"loopback-mode={mode}",
                f"loopback-target-pid={process_id}",
                "low-latency=true",
            ],
            output_path,
        )
        target = _WindowsProcessWitness(process_id)
        try:
            return self._start_capture(capture_id, command, output_path, "application", target=target)
        except BaseException:
            target.close()
            raise

    def start_device_capture(
        self,
        *,
        capture_id: str,
        output_path: Path,
        device_id: str | None,
        loopback: bool,
        source_mode: str,
    ) -> ActiveCapture:
        self._require_windows_gstreamer("WASAPI device capture")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        source_args = ["wasapi2src", "low-latency=true"]
        if loopback:
            source_args.append("loopback=true")
        if device_id:
            source_args.append(self._gst_string_property("device", device_id))
        command = self._pipeline_command(source_args, output_path)
        return self._start_capture(capture_id, command, output_path, source_mode)

    def _require_windows_gstreamer(self, capability: str) -> None:
        if os.name != "nt":
            raise CaptureError(f"{capability} is currently available only on Windows")
        if not shutil.which(self.settings.gst_launch_path):
            raise CaptureError(
                "GStreamer was not found. Install a Windows GStreamer build with the wasapi2 plugin."
            )

        if not self.capabilities()["device_capture"]:
            raise CaptureError(self.capabilities()["diagnostic"])

    def _start_capture(
        self,
        capture_id: str,
        command: list[str],
        output_path: Path,
        source_mode: str,
        *,
        target: Any = None,
    ) -> ActiveCapture:
        # Keep check, spawn, startup probe, and registration under one lock. A
        # split check/register sequence lets two callers spawn the same capture
        # ID and then overwrite one process handle, leaving an unowned recorder.
        with self._lock:
            if self._closed:
                raise CaptureError("Capture manager is shut down")
            if capture_id in self._captures:
                raise CaptureError(f"Capture {capture_id} is already active")
            if output_path.exists():
                raise CaptureError("Capture output already exists; refusing to overwrite source media")
            stderr_path = output_path.with_suffix(output_path.suffix + ".capture.log")
            stderr_path.unlink(missing_ok=True)
            started = time.monotonic()
            try:
                process = self._spawn(command, stderr_path)
            except OSError as exc:
                stderr_path.unlink(missing_ok=True)
                raise CaptureError("GStreamer capture could not be started") from exc
            self._spawned_count += 1
            capture = ActiveCapture(
                capture_id, process, output_path, command, stderr_path, source_mode,
                started_monotonic=started, target=target,
            )
            self._captures[capture_id] = capture
            try:
                time.sleep(0.1)
                if process.poll() is not None:
                    detail = self._read_capture_log(stderr_path)
                    raise CaptureError(detail or "GStreamer capture exited during startup")
            except BaseException:
                try:
                    self.stop(capture_id, failure="Capture startup interrupted or failed")
                except CaptureError:
                    pass
                raise
            return capture

    @staticmethod
    def _gst_string_property(name: str, value: str) -> str:
        # gst-launch re-parses argv as pipeline syntax, including quoted strings.
        # Escape separators, quotes and opaque WASAPI device IDs for that parser.
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'{name}="{escaped}"'

    def _pipeline_command(self, source_args: list[str], output_path: Path) -> list[str]:
        # Preserve the endpoint's native rate and channel count in the source WAV.
        # Transcription later creates a separate 16 kHz mono cache without destroying
        # the multichannel original. as_posix() prevents a Windows path's raw
        # backslashes from turning into a filename in the process working directory.
        location = self._gst_string_property("location", output_path.as_posix())
        return [
            self.settings.gst_launch_path,
            "-e",
            "-v",
            "--gst-debug-level=2",
            "--gst-debug-no-color",
            *source_args,
            "!",
            "audioconvert",
            "!",
            "audio/x-raw,format=S16LE",
            "!",
            "wavenc",
            "!",
            "filesink",
            location,
        ]

    @staticmethod
    def _spawn(command: list[str], stderr_path: Path) -> subprocess.Popen[Any]:
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        with stderr_path.open("wb") as stderr_stream:
            return subprocess.Popen(
                command,
                stdout=stderr_stream,
                stderr=stderr_stream,
                # A malformed GStreamer filesink property must not leave a
                # flattened-path WAV in whichever directory launched the app.
                # Keep relative process effects within this owned media folder.
                cwd=stderr_path.parent,
                creationflags=creationflags,
            )

    @staticmethod
    def _read_capture_log(stderr_path: Path) -> str:
        try:
            with stderr_path.open(encoding="utf-8", errors="replace") as stream:
                content = stream.read(8192).strip()
        except OSError:
            content = ""
        stderr_path.unlink(missing_ok=True)
        return content

    @staticmethod
    def _diagnostics(path: Path) -> dict[str, Any]:
        """Retain numeric evidence, never device IDs, commands, or raw log text."""
        result: dict[str, Any] = {"warnings": 0, "errors": 0, "dropped_buffer_warnings": 0,
                                  "discontinuity_warnings": 0, "source_caps": []}
        if path.exists():
            with path.open(encoding="utf-8", errors="replace") as stream:
                for line in stream:
                    lower = line.lower()
                    result["warnings"] += int(bool(re.search(r"\bwarn(?:ing)?\b", lower)))
                    result["errors"] += int(bool(re.search(r"\berror\b", lower)))
                    result["dropped_buffer_warnings"] += int("drop" in lower and ("buffer" in lower or "sample" in lower))
                    result["discontinuity_warnings"] += int("discont" in lower or "timestamp jump" in lower)
                    if "GstWasapi2Src" in line and "GstPad:src" in line and "caps =" in line:
                        rate = re.search(r"rate=\(int\)(\d+)", line)
                        channels = re.search(r"channels=\(int\)(\d+)", line)
                        if rate and channels:
                            caps = {"sample_rate": int(rate[1]), "channels": int(channels[1])}
                            if caps not in result["source_caps"]:
                                result["source_caps"].append(caps)
        return result

    def stop(self, capture_id: str, *, failure: str | None = None) -> Path:
        # Keep ownership (and reserve the ID) until wait has actually reaped it.
        with self._lock:
            capture = self._captures.get(capture_id)
            if not capture:
                raise CaptureError(f"Capture {capture_id} is not active")
            capture.stop_requested_monotonic = time.monotonic()
            unexpected_exit = capture.process.poll() is not None
            forced = False
            if not unexpected_exit:
                try:
                    capture.process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
                except Exception:
                    forced = True
                    capture.process.terminate()
                try:
                    capture.process.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    forced = True
                    capture.process.kill()
                    capture.process.wait(timeout=3)
            else:
                capture.process.wait()
            capture.ended_monotonic = time.monotonic()
            # Preserve strictly bounded stop provenance in memory even if the
            # stop API rejects the capture after recording usable WAV bytes.
            # An ended worker with a nonzero exit code is NOT a successful stop.
            exit_code = capture.process.returncode
            capture.stop_outcome = {
                "unexpected_exit": bool(unexpected_exit),
                "forced_termination": bool(forced),
                "exit_code": exit_code if isinstance(exit_code, int) else None,
            }
            self._captures.pop(capture_id)
            self._reaped_count += 1
            if capture.target is not None:
                capture.target.close()
            capture.diagnostics = self._diagnostics(capture.stderr_path)
            self._read_capture_log(capture.stderr_path)
            if failure or unexpected_exit or forced or capture.process.returncode != 0:
                # Keep recoverable media on failure, but never promote it to ready.
                raise CaptureError(failure or "GStreamer capture exited unexpectedly or required forced termination")
            try:
                metadata = ffprobe(capture.output_path, self.settings.ffprobe_path)
            except MediaError as exc:
                raise CaptureError("Capture ended without a readable WAV file") from exc
            if (metadata["format"] != "wav" or not metadata["has_audio"]
                    or not metadata["duration_ms"] or not metadata["sample_rate"] or not metadata["channels"]):
                raise CaptureError("Capture ended without usable WAV audio frames")
            return capture.output_path

    def reconcile_failures(self, on_failure: Callable[[str], None]) -> None:
        with self._lock:
            for capture in list(self._captures.values()):
                reason = None
                if capture.process.poll() is not None:
                    reason = "GStreamer capture exited unexpectedly"
                elif capture.target is not None and not capture.target.running():
                    reason = "Selected process exited"
                if reason:
                    try:
                        self.stop(capture.capture_id, failure=reason)
                    except Exception:
                        # Retain ownership and retry if OS cleanup is temporarily unavailable.
                        on_failure(capture.capture_id)

    def begin_shutdown(self) -> None:
        with self._lock:
            self._closed = True

    def process_audit(self) -> dict[str, int]:
        with self._lock:
            return {"spawned": self._spawned_count, "reaped": self._reaped_count,
                    "owned_remaining": len(self._captures)}

    def close(self) -> None:
        with self._lock:
            self._closed = True
            errors = []
            for capture_id in list(self._captures):
                try:
                    self.stop(capture_id)
                except Exception as exc:
                    errors.append(exc)
            if self._captures:
                raise CaptureError("Unable to reap all owned capture processes") from errors[-1]

    def get_capture(self, capture_id: str) -> ActiveCapture | None:
        with self._lock:
            return self._captures.get(capture_id)

    def active(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "id": item.capture_id,
                    "pid": item.process.pid,
                    "output_path": str(item.output_path),
                    "running": item.process.poll() is None,
                    "source_mode": item.source_mode,
                }
                for item in self._captures.values()
            ]
