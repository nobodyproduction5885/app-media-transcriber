from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from media_transcriber import __main__ as cli


def test_cli_rejects_non_loopback_host(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["media-transcriber", "--host", "0.0.0.0"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


def test_cli_reload_uses_side_effect_free_app_factory(monkeypatch):
    calls = []
    monkeypatch.setattr(
        sys,
        "argv",
        ["media-transcriber", "--reload", "--no-demo", "--port", "8877"],
    )
    monkeypatch.setattr(cli.uvicorn, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    cli.main()
    args, kwargs = calls[0]
    assert args == ("media_transcriber.app:create_default_app",)
    assert kwargs["factory"] is True
    assert kwargs["reload"] is True
    assert kwargs["port"] == 8877


def test_cli_direct_run_builds_application(monkeypatch, tmp_path):
    from media_transcriber import app as app_module
    from media_transcriber.config import Settings

    sentinel = object()
    settings = object()
    calls = []
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "media-transcriber",
            "--workspace",
            str(tmp_path),
            "--host",
            "127.0.0.1",
            "--port",
            "8766",
            "--no-demo",
        ],
    )
    monkeypatch.setattr(Settings, "load", classmethod(lambda cls: settings))
    monkeypatch.setattr(
        app_module,
        "create_app",
        lambda loaded_settings, seed_demo: sentinel,
    )
    monkeypatch.setattr(cli.uvicorn, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    cli.main()
    args, kwargs = calls[0]
    assert args == (sentinel,)
    assert kwargs["port"] == 8766


def test_source_verifier_allocates_isolated_pytest_basetemp(monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "verify.py"
    spec = importlib.util.spec_from_file_location("source_verifier", script)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    calls = []

    monkeypatch.setattr(
        verifier.shutil, "which",
        lambda name: {"node": "node", "pwsh": "pwsh"}.get(name),
    )
    monkeypatch.setattr(
        verifier,
        "run",
        lambda label, command, *, env=None: calls.append(
            (label, list(command), dict(env or {}))
        ),
    )
    assert verifier.main() == 0
    assert [label for label, _, _ in calls] == [
        "Python compile", "JavaScript syntax", "Tests and branch coverage",
        "PowerShell qualification matrix contract", "Doctor",
    ]

    _, powershell_argv, _ = calls[3]
    assert powershell_argv == [
        "pwsh", "-NoProfile", "-File", "tests/Test-RepoQualificationMatrix.ps1"
    ]
    _, argv, environment = calls[2]
    assert argv[argv.index("--basetemp") + 1] == str(
        Path(environment["MEDIA_TRANSCRIBER_WORKSPACE"]) / "pytest"
    )
