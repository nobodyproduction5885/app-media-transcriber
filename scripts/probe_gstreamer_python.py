"""Inspect preinstalled GStreamer Python API readiness without building pipelines.

This is a capability probe, not capture acceptance. The caller should run it in
an isolated Python process with GST_REGISTRY_UPDATE=no to avoid refreshing the
user's plugin registry during qualification.
"""
from __future__ import annotations

import json
import re
import sys
from typing import Any, Callable


def load_gst() -> Any:
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    return Gst


def inspect_gst(import_gst: Callable[[], Any] | None = None) -> dict[str, Any]:
    """Return only bounded, nonidentifying API and initialization evidence."""
    report: dict[str, Any] = {
        "SchemaVersion": 1,
        "Python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "GstImport": False,
        "GstInitialized": False,
        "GstVersion": None,
        "EOSAPI": False,
        "ParseLaunchAPI": False,
        "BusWaitAPI": False,
        "FailurePhase": None,
        "FailureType": None,
        "Status": "UNAVAILABLE",
    }

    try:
        gst = (import_gst or load_gst)()
    except Exception as exc:
        report["FailurePhase"] = "import"
        report["FailureType"] = type(exc).__name__
        return report

    report["GstImport"] = True
    try:
        # gst-python explicitly protects most APIs until Gst.init() is called.
        # Importing Gst alone does not initialize its override functions.
        if not gst.is_initialized():
            gst.init(None)
        if not gst.is_initialized():
            report["FailurePhase"] = "initialize"
            report["FailureType"] = "NotInitialized"
            report["Status"] = "ERROR"
            return report
        report["GstInitialized"] = True

        version = gst.version_string()
        if isinstance(version, str) and re.fullmatch(
            r"GStreamer\s+\d+(?:\.\d+){1,3}", version
        ):
            report["GstVersion"] = version

        report["EOSAPI"] = callable(getattr(gst.Event, "new_eos", None)) and callable(
            getattr(gst.Element, "send_event", None)
        )
        report["ParseLaunchAPI"] = callable(getattr(gst, "parse_launch", None))
        report["BusWaitAPI"] = callable(
            getattr(gst.Bus, "timed_pop_filtered", None)
        )
        report["Status"] = (
            "READY"
            if all(
                report[key] for key in ("EOSAPI", "ParseLaunchAPI", "BusWaitAPI")
            )
            else "INCOMPLETE"
        )
    except Exception as exc:
        report["FailurePhase"] = "initialize_or_inspect"
        report["FailureType"] = type(exc).__name__
        report["Status"] = "ERROR"
    return report


def main() -> int:
    print(json.dumps(inspect_gst(), ensure_ascii=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
