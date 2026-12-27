from __future__ import annotations

import argparse
import os
import threading
import webbrowser
from pathlib import Path

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Media Transcriber Workbench")
    parser.add_argument("--host", default=os.getenv("MEDIA_TRANSCRIBER_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("MEDIA_TRANSCRIBER_PORT", "8765")))
    parser.add_argument("--workspace", type=Path, help="Override the local data directory")
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--no-demo", action="store_true", help="Do not create the seeded demo session")
    parser.add_argument("--reload", action="store_true", help="Enable Uvicorn development reload")
    args = parser.parse_args()

    if args.host not in {"127.0.0.1", "localhost", "::1", "[::1]"}:
        parser.error("only loopback hosts are supported; use 127.0.0.1, localhost, or ::1")
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")

    if args.workspace:
        os.environ["MEDIA_TRANSCRIBER_WORKSPACE"] = str(args.workspace.resolve())
    if args.no_demo:
        os.environ["MEDIA_TRANSCRIBER_NO_DEMO"] = "1"
    os.environ["MEDIA_TRANSCRIBER_HOST"] = args.host
    os.environ["MEDIA_TRANSCRIBER_PORT"] = str(args.port)

    if args.open_browser:
        browser_host = "127.0.0.1" if args.host in {"::1", "[::1]"} else args.host
        threading.Timer(0.9, lambda: webbrowser.open(f"http://{browser_host}:{args.port}")).start()

    if args.reload:
        uvicorn.run(
            "media_transcriber.app:create_default_app",
            host=args.host,
            port=args.port,
            reload=True,
            factory=True,
            log_level="info",
        )
        return

    from .app import create_app
    from .config import Settings

    application = create_app(Settings.load(), seed_demo=not args.no_demo)
    uvicorn.run(
        application,
        host=args.host,
        port=args.port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
