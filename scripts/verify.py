from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(label: str, command: list[str], *, env: dict[str, str] | None = None) -> None:
    print(f"\n== {label} ==", flush=True)
    print(" ".join(command), flush=True)
    result = subprocess.run(command, cwd=ROOT, env=env, check=False)
    if result.returncode:
        raise SystemExit(f"{label} failed with exit code {result.returncode}")


def main() -> int:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    with tempfile.TemporaryDirectory(prefix="media-transcriber-verify-") as workspace:
        environment["MEDIA_TRANSCRIBER_WORKSPACE"] = workspace
        run(
            "Python compile",
            [sys.executable, "-m", "compileall", "-q", "src", "scripts", "tests"],
            env=environment,
        )
        if shutil.which("node"):
            run(
                "JavaScript syntax",
                ["node", "--check", "src/media_transcriber/static/app.js"],
                env=environment,
            )
        else:
            raise SystemExit("JavaScript syntax and behavioral regressions require Node")
        run(
            "Tests and branch coverage",
            [
                sys.executable,
                "-W",
                "error::ResourceWarning",
                "-m",
                "pytest",
                # Give each verification run a dedicated pytest temp root.
                # Windows shared temp reuse previously caused WinError 5 on
                # cleanup despite successful assertions.
                "--basetemp",
                str(Path(workspace) / "pytest"),
                "--cov=media_transcriber",
                "--cov-branch",
                "--cov-report=term-missing",
                "--cov-fail-under=75",
            ],
            env=environment,
        )
        pwsh = shutil.which("pwsh")
        if pwsh:
            run(
                "PowerShell qualification matrix contract",
                [pwsh, "-NoProfile", "-File", "tests/Test-RepoQualificationMatrix.ps1"],
                env=environment,
            )
        elif os.name == "nt":
            raise SystemExit("PowerShell 7.4+ is required to validate the Windows qualification procedure")
        else:
            print("PowerShell qualification matrix contract: SKIP (pwsh unavailable)", flush=True)
        run("Doctor", [sys.executable, "scripts/doctor.py"], env=environment)
    print("\nAll available validation gates passed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
