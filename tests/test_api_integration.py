"""Flask integration tests for Project 1 `/api/run`, `/api/status`, and UI.

Exercises the complete HTTP request -> validation -> ChatPromptTemplate ->
mocked LLM / Offline Demo Mode -> structured response -> JSON payload pipeline
without making live Gemini API calls or consuming API quota.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

import httpx
from langchain_core.runnables import RunnableLambda
from langchain_google_genai.chat_models import (
    ChatGoogleGenerativeAIError,
    GoogleAuthenticationError,
    GoogleInvalidRequestError,
    GoogleModelNotFoundError,
    GooglePermissionDeniedError,
    GoogleRateLimitError,
    OutputParserException,
)

SUITE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

from project1_prompt_automation.app import create_app  # noqa: E402
from project1_prompt_automation.gemini_service import (  # noqa: E402
    _build_cached_llm,
)
from project1_prompt_automation.prompt_chains import (  # noqa: E402
    EcommerceAutomationOutput,
    MAX_CONTEXT_LENGTH,
    MedicalAutomationOutput,
)
from project1_prompt_automation.tests.test_project1 import (  # noqa: E402
    sample_structured_responses,
)


class _RecordingStructuredLLM:
    """Fake LLM capturing `ChatPromptValue` inputs passed by LangChain."""

    def __init__(self, response_map: dict[type, object]) -> None:
        self._response_map = response_map
        self.captured_prompts: list[str] = []

    def with_structured_output(self, schema: type) -> RunnableLambda:
        """Record rendered prompt text and return the fixture for `schema`."""
        payload = self._response_map[schema]

        def _invoke(prompt_value):
            self.captured_prompts.append(prompt_value.to_string())
            return payload

        return RunnableLambda(_invoke)


class _FailingStructuredLLM:
    """Fake LLM raising a configured exception during `chain.invoke()`."""

    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def with_structured_output(self, _schema: type) -> RunnableLambda:
        """Return a runnable that always raises `self._exc`."""

        def _raise(_prompt_value):
            raise self._exc

        return RunnableLambda(_raise)


class ApiRunIntegrationTests(unittest.TestCase):
    """End-to-end Flask test-client tests for Project 1 routes."""

    def setUp(self) -> None:
        _build_cached_llm.cache_clear()
        self.app = create_app()
        self.client = self.app.test_client()

    def tearDown(self) -> None:
        _build_cached_llm.cache_clear()

    def test_frontend_html_assets_and_status_contract(self) -> None:
        with self.client.get("/") as home:
            self.assertEqual(home.status_code, 200)
            html = home.get_data(as_text=True)

        self.assertNotIn("{{", html)
        self.assertNotIn("{%", html)
        self.assertIn('href="static/style.css"', html)
        self.assertIn('src="static/script.js"', html)
        self.assertIn('id="modeSelect"', html)
        self.assertIn("Offline Demo Mode", html)

        with self.client.get("/static/style.css") as css_resp:
            self.assertEqual(css_resp.status_code, 200)
        with self.client.get("/static/script.js") as js_resp:
            self.assertEqual(js_resp.status_code, 200)

        status_resp = self.client.get("/api/status")
        self.assertEqual(status_resp.status_code, 200)
        status_json = status_resp.get_json()
        self.assertTrue(status_json["ok"])
        self.assertFalse(status_json["is_combined"])
        self.assertEqual(status_json["available_modes"], ["live", "demo"])
        self.assertEqual(status_json["default_mode"], "live")

        html_options = re.findall(
            r'<select id="taskSelect".*?</select>', html, flags=re.DOTALL
        )
        self.assertTrue(html_options)
        option_ids = re.findall(r'<option value="([^"]+)">', html_options[0])
        api_task_ids = [item["task_id"] for item in status_json["tasks"]]
        self.assertEqual(option_ids, api_task_ids)

    def test_api_run_live_mode_success_for_all_three_tasks(self) -> None:
        fake_llm = _RecordingStructuredLLM(sample_structured_responses())

        with patch(
            "project1_prompt_automation.prompt_chains.create_gemini_llm",
            return_value=fake_llm,
        ):
            r1 = self.client.post(
                "/api/run",
                json={
                    "task_id": "ecommerce_automation",
                    "prompt": "Automate return pre-checks for retail orders",
                    "mode": "live",
                },
            )
            self.assertEqual(r1.status_code, 200)
            p1 = r1.get_json()
            self.assertTrue(p1["ok"])
            self.assertEqual(p1["mode"], "live")
            self.assertFalse(p1["is_demo"])
            self.assertEqual(p1["task_id"], "ecommerce_automation")
            self.assertIn("benefits", p1["result"])

            r2 = self.client.post(
                "/api/run",
                json={
                    "task_id": "medical_automation",
                    "prompt": "Clinical documentation assistant for ER notes",
                },
            )
            self.assertEqual(r2.status_code, 200)
            p2 = r2.get_json()
            self.assertTrue(p2["ok"])
            self.assertFalse(p2["is_demo"])
            self.assertEqual(len(p2["result"]["pros"]), 5)
            self.assertEqual(len(p2["result"]["cons"]), 5)

            r3 = self.client.post(
                "/api/run",
                json={
                    "task_id": "quantum_vs_ai",
                    "prompt": "Compare logistics and clinical workloads",
                },
            )
            self.assertEqual(r3.status_code, 200)
            p3 = r3.get_json()
            self.assertTrue(p3["ok"])
            self.assertEqual(len(p3["result"]["comparisons"]), 3)
            for row in p3["result"]["comparisons"]:
                self.assertEqual(len(row["five_comparison_points"]), 5)

        self.assertEqual(len(fake_llm.captured_prompts), 3)
        self.assertIn("return pre-checks", fake_llm.captured_prompts[0])
        self.assertIn("Clinical documentation", fake_llm.captured_prompts[1])
        self.assertIn("logistics", fake_llm.captured_prompts[2])

    def test_api_run_offline_demo_mode_works_without_api_key(self) -> None:
        with patch.dict(
            os.environ,
            {"GOOGLE_API_KEY": "", "GEMINI_API_KEY": ""},
            clear=False,
        ):
            with patch(
                "project1_prompt_automation.gemini_service.load_environment"
            ):
                for task_id in (
                    "ecommerce_automation",
                    "medical_automation",
                    "quantum_vs_ai",
                ):
                    resp = self.client.post(
                        "/api/run",
                        json={
                            "task_id": task_id,
                            "prompt": f"Offline demo check for {task_id}",
                            "mode": "demo",
                        },
                    )
                    self.assertEqual(resp.status_code, 200)
                    body = resp.get_json()
                    self.assertTrue(body["ok"])
                    self.assertEqual(body["mode"], "demo")
                    self.assertTrue(body["is_demo"])
                    self.assertIn("Offline Demo", body["demo_notice"])
                    self.assertIn(task_id, body["prompt"])
                    self.assertIsInstance(body["result"], dict)

    def test_api_run_demo_mode_still_validates_inputs(self) -> None:
        resp = self.client.post(
            "/api/run",
            json={
                "task_id": "ecommerce_automation",
                "prompt": "   ",
                "mode": "demo",
            },
        )
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.get_json()["error_code"], "validation_error")

    def test_api_run_supports_legacy_focus_context_field(self) -> None:
        fake_llm = _RecordingStructuredLLM(sample_structured_responses())

        with patch(
            "project1_prompt_automation.prompt_chains.create_gemini_llm",
            return_value=fake_llm,
        ):
            resp = self.client.post(
                "/api/run",
                json={
                    "task_id": "ecommerce_automation",
                    "focus_context": "Legacy client payload",
                },
            )

        self.assertEqual(resp.status_code, 200)
        payload = resp.get_json()
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["prompt"], "Legacy client payload")
        self.assertEqual(payload["focus_context"], "Legacy client payload")

    def test_api_run_missing_request_data_and_invalid_json(self) -> None:
        empty_body = self.client.post("/api/run", data="")
        self.assertEqual(empty_body.status_code, 400)
        self.assertEqual(
            empty_body.get_json()["error_code"],
            "missing_request_data",
        )

        whitespace_body = self.client.post("/api/run", data="   \n  ")
        self.assertEqual(whitespace_body.status_code, 400)
        self.assertEqual(
            whitespace_body.get_json()["error_code"],
            "missing_request_data",
        )

        for req_kwargs in (
            {"data": "not-json", "content_type": "text/plain"},
            {"data": "{bad json", "content_type": "application/json"},
            {"json": ["unexpected", "list"]},
        ):
            resp = self.client.post("/api/run", **req_kwargs)
            self.assertEqual(resp.status_code, 400)
            body = resp.get_json()
            self.assertFalse(body["ok"])
            self.assertEqual(body["error_code"], "invalid_json")

    def test_api_run_rejects_invalid_inputs_and_bad_tasks(self) -> None:
        invalid_requests = [
            {"json": {"prompt": "missing task_id"}},
            {"json": {"task_id": "unknown_task", "prompt": "valid prompt"}},
            {"json": {"task_id": "ecommerce_automation"}},
            {"json": {"task_id": "ecommerce_automation", "prompt": "   \n "}},
            {"json": {"task_id": "ecommerce_automation", "prompt": 12345}},
            {
                "json": {
                    "task_id": "ecommerce_automation",
                    "prompt": "valid",
                    "mode": "unsupported_mode",
                }
            },
            {
                "json": {
                    "task_id": "ecommerce_automation",
                    "prompt": "bad\x00byte",
                }
            },
            {
                "json": {
                    "task_id": "ecommerce_automation",
                    "prompt": "a" * (MAX_CONTEXT_LENGTH + 1),
                }
            },
        ]

        for req_kwargs in invalid_requests:
            resp = self.client.post("/api/run", **req_kwargs)
            self.assertEqual(resp.status_code, 400)
            body = resp.get_json()
            self.assertFalse(body["ok"])
            self.assertEqual(body["error_code"], "validation_error")
            self.assertTrue(body["error"])

    def test_live_mode_does_not_fallback_when_api_key_missing(self) -> None:
        with patch.dict(
            os.environ,
            {"GOOGLE_API_KEY": "", "GEMINI_API_KEY": ""},
            clear=False,
        ):
            with patch(
                "project1_prompt_automation.gemini_service.load_environment"
            ):
                resp = self.client.post(
                    "/api/run",
                    json={
                        "task_id": "medical_automation",
                        "prompt": "Radiology workflow analysis",
                        "mode": "live",
                    },
                )

        self.assertEqual(resp.status_code, 503)
        body = resp.get_json()
        self.assertFalse(body["ok"])
        self.assertEqual(body["error_code"], "missing_api_key")
        self.assertIn("GOOGLE_API_KEY", body["error"])

    def test_api_run_maps_upstream_gemini_errors_to_502(self) -> None:
        failure_cases = [
            (GoogleAuthenticationError("bad auth"), "auth_failed"),
            (GooglePermissionDeniedError("denied"), "auth_failed"),
            (GoogleRateLimitError("rate limited"), "quota_exceeded"),
            (GoogleModelNotFoundError("no such model"), "model_not_found"),
            (GoogleInvalidRequestError("bad request"), "invalid_request"),
            (OutputParserException("invalid json"), "invalid_model_output"),
            (
                httpx.ConnectError("dns fail"),
                "network_error",
            ),
            (
                httpx.ReadTimeout("timed out"),
                "network_error",
            ),
            (ConnectionError("socket reset"), "network_error"),
            (ChatGoogleGenerativeAIError("generic chat"), "upstream_error"),
            (RuntimeError("unexpected failure"), "upstream_error"),
        ]

        for exc, expected_code in failure_cases:
            failing_llm = _FailingStructuredLLM(exc)
            with patch(
                "project1_prompt_automation.prompt_chains.create_gemini_llm",
                return_value=failing_llm,
            ):
                resp = self.client.post(
                    "/api/run",
                    json={
                        "task_id": "quantum_vs_ai",
                        "prompt": "Analyze failure resilience",
                        "mode": "live",
                    },
                )
            self.assertEqual(resp.status_code, 502)
            body = resp.get_json()
            self.assertFalse(body["ok"])
            self.assertEqual(body["error_code"], expected_code)
            self.assertTrue(body["error"])
            self.assertNotIn("is_demo", body)

        incomplete_dict_llm = _RecordingStructuredLLM(
            {
                next(iter(sample_structured_responses())): {
                    "summary": "Only one field present",
                }
            }
        )
        with patch(
            "project1_prompt_automation.prompt_chains.create_gemini_llm",
            return_value=incomplete_dict_llm,
        ):
            resp = self.client.post(
                "/api/run",
                json={
                    "task_id": "ecommerce_automation",
                    "prompt": "Test incomplete dict response",
                },
            )
        self.assertEqual(resp.status_code, 502)
        self.assertEqual(
            resp.get_json()["error_code"],
            "invalid_model_output",
        )

        valid_responses = sample_structured_responses()
        mismatched_model_llm = _RecordingStructuredLLM(
            {
                EcommerceAutomationOutput: valid_responses[
                    MedicalAutomationOutput
                ]
            }
        )
        with patch(
            "project1_prompt_automation.prompt_chains.create_gemini_llm",
            return_value=mismatched_model_llm,
        ):
            resp = self.client.post(
                "/api/run",
                json={
                    "task_id": "ecommerce_automation",
                    "prompt": "Test mismatched structured response",
                },
            )
        self.assertEqual(resp.status_code, 502)
        self.assertEqual(
            resp.get_json()["error_code"],
            "invalid_model_output",
        )

    def test_api_never_leaks_secrets_in_responses_or_logs(self) -> None:
        secret = "AIzaSySuperSecretIntegrationTestKey987654"
        with patch.dict(
            os.environ,
            {"GOOGLE_API_KEY": secret, "GEMINI_MODEL": "gemini-2.5-flash"},
            clear=False,
        ):
            with patch(
                "project1_prompt_automation.gemini_service.load_environment"
            ):
                status_resp = self.client.get("/api/status")
                self.assertEqual(status_resp.status_code, 200)
                self.assertTrue(status_resp.get_json()["gemini"]["configured"])
                self.assertNotIn(secret, status_resp.get_data(as_text=True))

                failing_llm = _FailingStructuredLLM(
                    RuntimeError(f"Connection error with key {secret}")
                )
                with patch(
                    "project1_prompt_automation.prompt_chains."
                    "create_gemini_llm",
                    return_value=failing_llm,
                ):
                    with self.assertLogs(
                        "project1_prompt_automation", level=logging.WARNING
                    ) as captured:
                        run_resp = self.client.post(
                            "/api/run",
                            json={
                                "task_id": "ecommerce_automation",
                                "prompt": "Test secret leakage guard",
                            },
                        )

                self.assertEqual(run_resp.status_code, 502)
                self.assertNotIn(secret, run_resp.get_data(as_text=True))
                joined_logs = "\n".join(captured.output)
                self.assertNotIn(secret, joined_logs)

    def test_api_run_unexpected_server_error_returns_500_json(self) -> None:
        with patch(
            "project1_prompt_automation.blueprint.run_prompt_task",
            side_effect=RuntimeError("boom-secret-detail"),
        ):
            with self.assertLogs(
                "project1_prompt_automation", level=logging.ERROR
            ):
                resp = self.client.post(
                    "/api/run",
                    json={
                        "task_id": "ecommerce_automation",
                        "prompt": "Trigger unexpected error",
                    },
                )

        self.assertEqual(resp.status_code, 500)
        body = resp.get_json()
        self.assertFalse(body["ok"])
        self.assertEqual(body["error_code"], "internal_error")
        self.assertEqual(body["error"], "Unexpected server error. Please try again.")
        self.assertNotIn("RuntimeError", body["error"])
        self.assertNotIn("boom-secret-detail", body["error"])


if __name__ == "__main__":
    unittest.main()
