"""Gemini API configuration, client caching, and error handling for Project 1.

Loads API credentials securely from local or suite-level `.env` files without
hardcoding secrets or leaking them in responses or error messages.
"""

from __future__ import annotations

from functools import lru_cache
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
_PLACEHOLDER_KEYS = frozenset(
    {
        "",
        "your_gemini_api_key_here",
        "your_google_api_key_here",
        "replace_me",
    }
)
_ENV_LOADED = False


class ConfigurationError(RuntimeError):
    """Raised when required Gemini API configuration is missing or invalid."""


class GeminiServiceError(RuntimeError):
    """Raised when a Gemini API call fails or returns invalid output."""


def load_environment(force: bool = False) -> None:
    """Load environment variables from `.env` files once per process.

    Loads `project1_prompt_automation/.env` first and `hackathon-suite/.env`
    second, both with `override=False`, so explicit process environment
    variables always take precedence while project-local `.env` overrides
    the shared suite `.env`.

    Args:
        force: When True, re-read `.env` files even if already loaded.
    """
    global _ENV_LOADED
    if _ENV_LOADED and not force:
        return

    local_env = PROJECT_DIR / ".env"
    root_env = ROOT_DIR / ".env"

    if local_env.is_file():
        load_dotenv(dotenv_path=local_env, override=False)
    if root_env.is_file():
        load_dotenv(dotenv_path=root_env, override=False)

    _ENV_LOADED = True


def _resolve_api_key() -> tuple[str | None, str]:
    """Return `(api_key, env_var_name)` if a valid key is configured."""
    load_environment()
    for var_name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        value = (os.getenv(var_name) or "").strip()
        if (
            value
            and value.lower() not in _PLACEHOLDER_KEYS
            and not any(ch.isspace() for ch in value)
        ):
            return value, var_name
    return None, "GOOGLE_API_KEY"


def get_gemini_model_name() -> str:
    """Return the configured Gemini model name or the safe default."""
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


@lru_cache(maxsize=4)
def _build_cached_llm(
    api_key: str,
    model_name: str,
    temperature: float,
) -> ChatGoogleGenerativeAI:
    """Instantiate and cache the LangChain Gemini client by credential tuple.

    Caching by `(api_key, model_name, temperature)` avoids recreating the
    underlying SDK client and HTTP pool on every request while remaining safe
    if environment variables are updated.
    """
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=temperature,
        thinking_level="low",
        max_retries=2,
        timeout=180,
    )


def create_gemini_llm(
    temperature: float = 0.2,
    model_name: str | None = None,
) -> ChatGoogleGenerativeAI:
    """Return a configured `ChatGoogleGenerativeAI` client.

    Args:
        temperature: Sampling temperature passed to the Gemini model.
        model_name: Optional override for `GEMINI_MODEL`.

    Raises:
        ConfigurationError: If no valid API key is present in the environment.
    """
    api_key, _ = _resolve_api_key()
    if not api_key:
        raise ConfigurationError(
            "Gemini API key is not configured. Copy `.env.example` to `.env` "
            "in `hackathon-suite/` or `project1_prompt_automation/` and set "
            "`GOOGLE_API_KEY`."
        )

    selected_model = (model_name or get_gemini_model_name()).strip()
    return _build_cached_llm(api_key, selected_model, temperature)


def invoke_structured_chain(chain: Any, payload: dict[str, Any]) -> Any:
    """Execute a LangChain runnable and map API errors to safe exceptions.

    Translates low-level Google/LangChain exceptions into user-friendly
    `GeminiServiceError` messages without exposing raw request details or keys.
    """
    try:
        return chain.invoke(payload)
    except ConfigurationError:
        raise
    except (GoogleAuthenticationError, GooglePermissionDeniedError) as exc:
        raise GeminiServiceError(
            "Gemini authentication failed. Please verify your GOOGLE_API_KEY "
            "in `.env`."
        ) from exc
    except GoogleRateLimitError as exc:
        raise GeminiServiceError(
            "Gemini API rate limit or quota exceeded. Please wait a moment "
            "and try again."
        ) from exc
    except GoogleModelNotFoundError as exc:
        raise GeminiServiceError(
            f"Configured Gemini model '{get_gemini_model_name()}' was not "
            "found or is unavailable."
        ) from exc
    except GoogleInvalidRequestError as exc:
        raise GeminiServiceError(
            "The request was rejected by Gemini. Please shorten or adjust "
            "your input."
        ) from exc
    except OutputParserException as exc:
        raise GeminiServiceError(
            "Gemini returned a response that did not match the expected "
            "structured format. Please retry."
        ) from exc
    except ChatGoogleGenerativeAIError as exc:
        raise GeminiServiceError(
            "Gemini service returned an error while generating the response."
        ) from exc
    except Exception as exc:
        # Expose only the exception class name so raw error text cannot leak
        # URLs, headers, or sensitive credentials.
        raise GeminiServiceError(
            "Unexpected error while communicating with Gemini: "
            f"{type(exc).__name__}"
        ) from exc
