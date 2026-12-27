from pathlib import Path
import shutil
import subprocess


def test_browser_recovery_behaviors():
    node = shutil.which("node")
    assert node, "Node is required for browser safety regressions"
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([node, str(root / "tests/longform_browser.cjs"),
                             str(root / "src/media_transcriber/static/app.js")],
                            capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stdout + result.stderr
