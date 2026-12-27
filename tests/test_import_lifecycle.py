from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_importing_app_module_has_no_workspace_side_effect(tmp_path: Path):
    workspace = tmp_path / "import-only-workspace"
    environment = os.environ.copy()
    environment["MEDIA_TRANSCRIBER_WORKSPACE"] = str(workspace)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import media_transcriber.app; print('imported')",
        ],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "imported"
    assert not workspace.exists()
