"""Flask Blueprint for Project 1: Prompt Automation (Gemini + LangChain).

Serves the standalone `index.html` frontend and JSON APIs (`/api/status`,
`/api/run`) without Jinja template rendering, working both standalone at `/`
and mounted under `/prompt-automation/` in `combined_evaluation/`.
"""

from __future__ import annotations

from pathlib import Path

from flask import Blueprint, current_app, jsonify, request, send_from_directory

from .gemini_service import (
    ConfigurationError,
    GeminiServiceError,
    get_gemini_status,
)
from .prompt_chains import ValidationError, list_tasks, run_prompt_task

PROJECT_DIR = Path(__file__).resolve().parent

prompt_automation_bp = Blueprint(
    "prompt_automation",
    __name__,
    static_folder="static",
)


@prompt_automation_bp.get("/")
def index():
    """Serve the standalone HTML5 `index.html` directly."""
    return send_from_directory(PROJECT_DIR, "index.html")


@prompt_automation_bp.get("/api/status")
def api_status():
    """Return non-sensitive Gemini readiness, task metadata, and hub flag."""
    return jsonify(
        {
            "ok": True,
            "is_combined": "combined_dashboard" in current_app.view_functions,
            "gemini": get_gemini_status(),
            "tasks": list_tasks(),
        }
    )


@prompt_automation_bp.post("/api/run")
def run_task_api():
    """Validate request JSON and run the selected LangChain + Gemini task."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return (
            jsonify(
                {
                    "ok": False,
                    "error": (
                        "Invalid JSON request body. Send "
                        "{'task_id': ..., 'prompt': ...}."
                    ),
                }
            ),
            400,
        )

    task_id = payload.get("task_id")
    # Support both `prompt` (current UI) and `focus_context` (legacy callers).
    user_prompt = payload.get("prompt")
    if user_prompt is None:
        user_prompt = payload.get("focus_context", "")

    try:
        output = run_prompt_task(task_id=task_id, focus_context=user_prompt)
        return jsonify({"ok": True, **output}), 200
    except ValidationError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except ConfigurationError as exc:
        # 503 indicates the server is up but missing API key configuration.
        return jsonify({"ok": False, "error": str(exc)}), 503
    except GeminiServiceError as exc:
        # 502 signals an upstream Gemini or structured-output failure.
        return jsonify({"ok": False, "error": str(exc)}), 502
    except Exception as exc:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": (
                        f"Unexpected server error ({type(exc).__name__}). "
                        "Please try again."
                    ),
                }
            ),
            500,
        )
