"""Standalone local Flask application entrypoint for Project 1.

Supports running via:
- Double-clicking `run.bat` inside `project1_prompt_automation/`
- `python app.py` (or `python app.py --open-browser`)
- `python -m project1_prompt_automation.app` from `hackathon-suite/`
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import socket
import sys
import threading
import time
import webbrowser

from flask import Flask

_SUITE_ROOT = Path(__file__).resolve().parent.parent
if str(_SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SUITE_ROOT))

from project1_prompt_automation.blueprint import (  # noqa: E402
    prompt_automation_bp,
)
from project1_prompt_automation.gemini_service import (  # noqa: E402
    get_gemini_status,
    load_environment,
)


def create_app() -> Flask:
    """Create and configure the standalone Flask application for Project 1."""
    load_environment()
    flask_app = Flask(__name__)
    flask_app.config["JSON_SORT_KEYS"] = False
    flask_app.register_blueprint(prompt_automation_bp, url_prefix="/")
    return flask_app


def _is_port_open(host: str, port: int) -> bool:
    """Return True if a TCP service is already listening on `(host, port)`."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def _open_browser_when_ready(
    host: str,
    port: int,
    timeout_seconds: float = 15.0,
) -> None:
    """Poll until Flask accepts TCP connections, then open the browser."""
    deadline = time.monotonic() + timeout_seconds
    url = f"http://{host}:{port}/"
    while time.monotonic() < deadline:
        if _is_port_open(host, port):
            webbrowser.open(url)
            return
        time.sleep(0.25)


app = create_app()


def main(argv: list[str] | None = None) -> int:
    """Run the local Flask server and optionally open the browser."""
    parser = argparse.ArgumentParser(
        description="Run Project 1: AI Prompt Automation Studio."
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the app in the default browser once the server is ready.",
    )
    args = parser.parse_args(argv)

    host = "127.0.0.1"
    port = int(os.getenv("PROJECT1_PORT", os.getenv("PORT", "5001")))
    debug = os.getenv("FLASK_DEBUG", "false").strip().lower() == "true"

    if _is_port_open(host, port):
        url = f"http://{host}:{port}/"
        print(f"Project 1 is already running at {url}")
        if args.open_browser:
            webbrowser.open(url)
        return 0

    status = get_gemini_status()
    print("=" * 60)
    print("  Project 1: AI Prompt Automation Studio")
    print(f"  URL   : http://{host}:{port}/")
    print(f"  Model : {status['model']}")
    print(
        "  API Key: Configured"
        if status["configured"]
        else "  API Key: NOT CONFIGURED (set GOOGLE_API_KEY in .env)"
    )
    print("  Press Ctrl+C or close this window to stop the server.")
    print("=" * 60)

    if args.open_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            args=(host, port),
            daemon=True,
        ).start()

    # Disable Werkzeug's reloader so `--open-browser` cannot launch twice.
    app.run(host=host, port=port, debug=debug, use_reloader=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
