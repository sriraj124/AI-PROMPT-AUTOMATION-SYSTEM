"""Gemini API configuration and error-handling service for Project 1.

Loads API credentials securely from the root `.env` file (with fallback to a
local project `.env`) without ever hardcoding secrets or exposing them to users.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import (
    ChatGoogleGenerativeAIError,
    GoogleAuthenticationError,
    GoogleInvalidRequestError,
    GoogleModelNotFoundError,
    GooglePermissionDeniedError,
    GoogleRateLimitError,
    OutputParserException,
)

PROJECT_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_DIR.parent

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_google_api_key_here",
    "replace_me",
}


class ConfigurationError(RuntimeError):
    """Raised when required Gemini API configuration is missing or invalid."""


class GeminiServiceError(RuntimeError):
    """Raised when a Gemini API call fails or returns an unparseable response."""



def load_environment() -> None:
    """Load Project 1 environment variables from .env files."""
    root_env = ROOT_DIR / ".env"
    local_env = PROJECT_DIR / ".env"

    if root_env.is_file():
        load_dotenv(dotenv_path=root_env, override=False)

    if local_env.is_file():
        load_dotenv(dotenv_path=local_env, override=True)



def _resolve_api_key() -> tuple[str | None, str]:
    """Return `(api_key, env_var_name)` after loading `.env` files."""
    load_environment()
    for var_name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        value = (os.getenv(var_name) or "").strip()
        if value and value.lower() not in _PLACEHOLDER_KEYS:
            return value, var_name
    return None, "GOOGLE_API_KEY"


def get_gemini_model_name() -> str:
    """Return the configured Gemini model name, falling back to a safe default."""
    load_environment()
    configured = (os.getenv("GEMINI_MODEL") or "").strip()
    return configured or DEFAULT_GEMINI_MODEL


def get_gemini_status() -> dict[str, Any]:
    """Return non-sensitive readiness metadata for the UI status indicator."""
    api_key, source_var = _resolve_api_key()
    return {
        "configured": bool(api_key),
        "model": get_gemini_model_name(),
        "env_var": source_var,
    }


def create_gemini_llm(
    temperature: float = 0.2,
    model_name: str | None = None,
) -> ChatGoogleGenerativeAI:
    """Create a configured `ChatGoogleGenerativeAI` client.

    Raises:
        ConfigurationError: If `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) is missing.
    """
    api_key, _ = _resolve_api_key()
    if not api_key:
        raise ConfigurationError(
            "Gemini API key is not configured. Copy `.env.example` to `.env` in "
            "the `hackathon-suite` root directory and set `GOOGLE_API_KEY`."
        )

    selected_model = (model_name or get_gemini_model_name()).strip()
    return ChatGoogleGenerativeAI(
    model=selected_model,
    google_api_key=api_key,
    thinking_level="low",
    max_retries=2,
    timeout=180,
)
    


def invoke_structured_chain(chain: Any, payload: dict[str, Any]) -> Any:
    """Execute a LangChain runnable and translate API failures into safe errors."""
    try:
        return chain.invoke(payload)
    except ConfigurationError:
        raise
    except (GoogleAuthenticationError, GooglePermissionDeniedError) as exc:
        raise GeminiServiceError(
            "Gemini authentication failed. Please verify your GOOGLE_API_KEY in `.env`."
        ) from exc
    except GoogleRateLimitError as exc:
        raise GeminiServiceError(
            "Gemini API rate limit or quota exceeded. Please wait a moment and try again."
        ) from exc
    except GoogleModelNotFoundError as exc:
        raise GeminiServiceError(
            f"Configured Gemini model '{get_gemini_model_name()}' was not found or is unavailable."
        ) from exc
    except GoogleInvalidRequestError as exc:
        raise GeminiServiceError(
            "The request was rejected by Gemini. Please shorten or adjust your input."
        ) from exc
    except OutputParserException as exc:
        raise GeminiServiceError(
            "Gemini returned a response that did not match the expected structured format. Please retry."
        ) from exc
    except ChatGoogleGenerativeAIError as exc:
        raise GeminiServiceError(
            "Gemini service returned an error while generating the response."
        ) from exc
    except Exception as exc:
        raise GeminiServiceError(
            f"Unexpected error while communicating with Gemini: {type(exc).__name__}"
        ) from exc
