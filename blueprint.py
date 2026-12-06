"""Flask Blueprint for Project 1: Prompt Automation (Gemini + LangChain).

Serves the standalone `index.html` frontend and JSON APIs (`/api/status`,
`/api/run`) without Jinja template rendering, working both standalone at `/`
and mounted under `/prompt-automation/` in `combined_evaluation/`.
"""

from __future__ import annotations

import logging
from pathlib import Path

from flask import Blueprint, current_app, jsonify, request, send_from_directory

from .gemini_service import (
    ConfigurationError,
    GeminiServiceError,
    get_gemini_status,
)
from .prompt_chains import (
    VALID_MODES,
    ValidationError,
    list_tasks,
    run_prompt_task,
)

logger = logging.getLogger(__name__)
PROJECT_DIR = Path(__file__).resolve().parent

prompt_automation_bp = Blueprint(
    "prompt_automation",
    __name__,
    static_folder="static",
)


def _error_response(message: str, error_code: str, status_code: int):
    """Build a consistent, secret-free JSON error response."""
    return (
        jsonify(
            {
                "ok": False,
                "error": message,
                "error_code": error_code,
            }
        ),
        status_code,
    )


@prompt_automation_bp.get("/")
def index():
    """Serve the standalone HTML5 `index.html` directly."""
    return send_from_directory(PROJECT_DIR, "index.html")


@prompt_automation_bp.get("/api/status")
def api_status():
    """Return non-sensitive Gemini readiness, modes, tasks, and hub flag."""
    return jsonify(
        {
            "ok": True,
            "is_combined": "combined_dashboard" in current_app.view_functions,
            "gemini": get_gemini_status(),
            "available_modes": list(VALID_MODES),
            "default_mode": "live",
            "tasks": list_tasks(),
        }
    )


@prompt_automation_bp.post("/api/run")
def run_task_api():
    """Validate request JSON and run Live Gemini or Offline Demo Mode."""
    raw_body = request.get_data(cache=True)
    if not raw_body or not raw_body.strip():
        logger.info("Rejected empty /api/run request body")
        return _error_response(
            "Request body is missing. Send JSON with 'task_id' and 'prompt'.",
            error_code="missing_request_data",
            status_code=400,
        )

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        logger.info("Rejected invalid JSON body on /api/run")
        return _error_response(
            "Invalid JSON request body. Send a JSON object with "
            "'task_id' and 'prompt'.",
            error_code="invalid_json",
            status_code=400,
        )

    task_id = payload.get("task_id")
    mode = payload.get("mode", "live")
    # Support both `prompt` (current UI) and `focus_context` (legacy callers).
    user_prompt = payload.get("prompt")
    if user_prompt is None:
        user_prompt = payload.get("focus_context", "")

    try:
        output = run_prompt_task(
            task_id=task_id,
            focus_context=user_prompt,
            mode=mode,
        )
        return jsonify({"ok": True, **output}), 200
    except ValidationError as exc:
        logger.info(
            "Validation error on /api/run task=%s mode=%s",
            task_id,
            mode,
        )
        return _error_response(
            str(exc),
            error_code="validation_error",
            status_code=400,
        )
    except ConfigurationError as exc:
        # 503 indicates the server is up but missing API key configuration.
        return _error_response(
            str(exc),
            error_code=exc.error_code,
            status_code=503,
        )
    except GeminiServiceError as exc:
        # 502 signals an upstream Gemini or structured-output failure.
        return _error_response(
            str(exc),
            error_code=exc.error_code,
            status_code=502,
        )
    except Exception as exc:
        # Never return tracebacks or raw exception strings to the client.
        logger.error(
            "Unexpected server error on /api/run task=%s exc_type=%s",
            task_id,
            type(exc).__name__,
        )
        return _error_response(
            "Unexpected server error. Please try again.",
            error_code="internal_error",
            status_code=500,
        )
