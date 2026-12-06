"""Gemini API configuration, client caching, and error handling for Project 1.

Loads API credentials securely from local or suite-level `.env` files without
hardcoding secrets or leaking them in responses, logs, or error messages.
"""

from __future__ import annotations

from functools import lru_cache
import logging
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import httpx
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

logger = logging.getLogger(__name__)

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

    error_code = "missing_api_key"


class GeminiServiceError(RuntimeError):
    """Raised when an upstream Gemini call fails or returns invalid output."""

    def __init__(
        self,
        message: str,
        error_code: str = "upstream_error",
    ) -> None:
        super().__init__(message)
        self.error_code = error_code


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
        logger.warning("Gemini request blocked: GOOGLE_API_KEY not configured")
        raise ConfigurationError(
            "Gemini API key is not configured for Live Gemini Mode. Set "
            "`GOOGLE_API_KEY` in `.env`, or switch to Offline Demo Mode."
        )

    selected_model = (model_name or get_gemini_model_name()).strip()
    return _build_cached_llm(api_key, selected_model, temperature)


def invoke_structured_chain(chain: Any, payload: dict[str, Any]) -> Any:
    """Execute a LangChain runnable and map API errors to safe exceptions.

    Logs only non-sensitive metadata (`error_code` and exception class name)
    server-side and returns clear messages without exposing secrets.
    """
    try:
        return chain.invoke(payload)
    except ConfigurationError:
        raise
    except (GoogleAuthenticationError, GooglePermissionDeniedError) as exc:
        logger.warning(
            "Gemini authentication error (%s)", type(exc).__name__
        )
        raise GeminiServiceError(
            "Gemini authentication failed. Verify your `GOOGLE_API_KEY` in "
            "`.env` or use Offline Demo Mode.",
            error_code="auth_failed",
        ) from exc
    except GoogleRateLimitError as exc:
        logger.warning(
            "Gemini quota/rate limit error (%s)", type(exc).__name__
        )
        raise GeminiServiceError(
            "Gemini API quota or rate limit exceeded. Wait and retry, "
            "or switch to Offline Demo Mode.",
            error_code="quota_exceeded",
        ) from exc
    except GoogleModelNotFoundError as exc:
        logger.warning("Gemini model not found (%s)", type(exc).__name__)
        raise GeminiServiceError(
            f"Configured Gemini model '{get_gemini_model_name()}' was not "
            "found or is unavailable.",
            error_code="model_not_found",
        ) from exc
    except GoogleInvalidRequestError as exc:
        logger.warning("Gemini invalid request (%s)", type(exc).__name__)
        raise GeminiServiceError(
            "The request was rejected by Gemini. Please shorten or adjust "
            "your prompt.",
            error_code="invalid_request",
        ) from exc
    except OutputParserException as exc:
        logger.warning(
            "Gemini structured output parsing failed (%s)",
            type(exc).__name__,
        )
        raise GeminiServiceError(
            "Gemini returned a response that did not match the expected "
            "structured format. Please retry.",
            error_code="invalid_model_output",
        ) from exc
    except (
        httpx.TimeoutException,
        httpx.RequestError,
        TimeoutError,
        ConnectionError,
        OSError,
    ) as exc:
        logger.warning(
            "Gemini network/connectivity failure (%s)", type(exc).__name__
        )
        raise GeminiServiceError(
            "Could not reach the Gemini API due to a network or timeout "
            "issue. Check your internet connection or use Offline Demo Mode.",
            error_code="network_error",
        ) from exc
    except ChatGoogleGenerativeAIError as exc:
        logger.warning("Gemini client error (%s)", type(exc).__name__)
        raise GeminiServiceError(
            "Gemini service returned an error while generating the response.",
            error_code="upstream_error",
        ) from exc
    except Exception as exc:
        # Log and report only the exception class name so raw error text
        # cannot leak URLs, request headers, or credentials.
        logger.warning(
            "Unexpected Gemini invocation error (%s)", type(exc).__name__
        )
        raise GeminiServiceError(
            "Unexpected error while communicating with Gemini: "
            f"{type(exc).__name__}",
            error_code="upstream_error",
        ) from exc
