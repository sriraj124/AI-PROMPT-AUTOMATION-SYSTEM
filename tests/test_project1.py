"""Unit tests for Project 1 schemas, validation, caching, and launcher."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from flask import Flask
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI

SUITE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

from project1_prompt_automation.app import (  # noqa: E402
    create_app,
    main as app_main,
)
from project1_prompt_automation.blueprint import (  # noqa: E402
    prompt_automation_bp,
)
from project1_prompt_automation.demo_service import (  # noqa: E402
    DEMO_NOTICE,
    run_demo_task,
)
from project1_prompt_automation.gemini_service import (  # noqa: E402
    ConfigurationError,
    GeminiServiceError,
    _build_cached_llm,
    create_gemini_llm,
    get_gemini_status,
)
from project1_prompt_automation.prompt_chains import (  # noqa: E402
    MAX_CONTEXT_LENGTH,
    TASKS,
    CriticalityComparisonRow,
    EcommerceAutomationOutput,
    MedicalAutomationOutput,
    QuantumVsAIOutput,
    ValidationError,
    list_tasks,
    run_prompt_task,
    validate_execution_mode,
    validate_task_input,
)


class _FakeStructuredLLM:
    """Minimal LLM double supporting LangChain's `with_structured_output`."""

    def __init__(self, response_map: dict[type, object]) -> None:
        self._response_map = response_map

    def with_structured_output(self, schema: type) -> RunnableLambda:
        """Return a runnable yielding the fixture for `schema`."""
        payload = self._response_map[schema]
        return RunnableLambda(lambda _prompt_value: payload)


def sample_structured_responses() -> dict[type, object]:
    """Build valid Pydantic response fixtures for all three challenge tasks."""
    return {
        EcommerceAutomationOutput: EcommerceAutomationOutput(
            summary=(
                "Medium-criticality ecommerce workflows are strong automation "
                "candidates with guardrails."
            ),
            feasibility_rating="High (with deterministic validation)",
            feasibility_points=[
                "Order triage and FAQ routing fit mature LLM classification.",
                "Catalog tagging integrates cleanly with existing PIM APIs.",
                "Inventory low-stock alerts rely on structured thresholds.",
                "Standard return pre-checks follow explicit policy rules.",
            ],
            benefits=[
                "Faster customer responses across peak shopping periods.",
                "Consistent product taxonomy with lower manual effort.",
                "Reduced support triage cost with human escalation.",
                "Higher return-workflow throughput via policy checks.",
            ],
            risks=[
                "Hallucinated refund eligibility can erode customer trust.",
                "Stale inventory feeds may trigger inaccurate stock promises.",
                "Prompt injection via customer ticket text.",
                "Edge-case pricing or promo conflicts.",
            ],
            mitigations=[
                "Enforce deterministic database checks before refund actions.",
                "Require human approval above a dollar threshold.",
                "Sanitize user text and isolate system instructions.",
                "Log every automated decision for audit and rollback.",
            ],
        ),
        MedicalAutomationOutput: MedicalAutomationOutput(
            human_oversight_notice=(
                "AI serves strictly as clinical decision support under "
                "licensed human supervision, prioritizing patient safety and "
                "privacy rather than autonomous diagnosis or treatment."
            ),
            pros=[
                "Reduces clinician charting and documentation burden.",
                "Highlights urgent imaging or lab flags for faster review.",
                "Summarizes complex longitudinal patient records.",
                "Standardizes guideline checklists for clinicians.",
                "Supports multilingual patient education under approval.",
            ],
            cons=[
                "Cannot replace clinical judgment or physical examination.",
                "Performance degrades on rare or underrepresented groups.",
                "High regulatory and validation burden before deployment.",
                "Risk of automation bias if clinicians over-trust outputs.",
                "Requires continuous post-deployment monitoring.",
            ],
            risks=[
                "Incorrect triage priority could delay critical patient care.",
                "Protected health information exposure if privacy fails.",
                "Demographic bias across patient cohorts.",
                "Unclear medico-legal accountability without strict sign-off.",
            ],
            mitigations=[
                "Mandate licensed clinician sign-off on every recommendation.",
                "Enforce HIPAA/GDPR encryption and access controls.",
                "Display uncertainty indicators and source evidence.",
                "Conduct prospective validation and continuous safety audits.",
            ],
        ),
        QuantumVsAIOutput: QuantumVsAIOutput(
            overview=(
                "Classical AI dominates today across criticality tiers, while "
                "Quantum Computing remains specialized."
            ),
            comparisons=[
                CriticalityComparisonRow(
                    criticality_level="Low Criticality",
                    suitable_use_cases=(
                        "Content drafting, recommendations, basic tagging"
                    ),
                    ai_strengths_and_limitations=(
                        "Mature, fast, low-cost; limited by prompt quality."
                    ),
                    quantum_strengths_and_limitations=(
                        "High hardware overhead and noise; no advantage here."
                    ),
                    five_comparison_points=[
                        "Readiness: AI is production-ready; Quantum is niche.",
                        "Cost: AI runs cheaply; Quantum access is expensive.",
                        "Latency: AI is fast; Quantum queues add delay.",
                        "Accuracy: AI fits language; Quantum adds little.",
                        "Tooling: AI ecosystems are mature; Quantum is early.",
                    ],
                    recommended_choice="AI — immediate ROI and simple setup.",
                ),
                CriticalityComparisonRow(
                    criticality_level="Medium Criticality",
                    suitable_use_cases=(
                        "Supply-chain routing, forecasting, support triage"
                    ),
                    ai_strengths_and_limitations=(
                        "Strong pattern recognition; needs drift guardrails."
                    ),
                    quantum_strengths_and_limitations=(
                        "NP-hard optimization; NISQ noise limits scale."
                    ),
                    five_comparison_points=[
                        "Fit: AI handles text; Quantum targets routing.",
                        "Scalability: AI scales today; qubits remain limited.",
                        "Reliability: AI uses checks; Quantum has gate noise.",
                        "Integration: AI uses REST APIs; Quantum is hybrid.",
                        "ROI Horizon: AI saves now; Quantum is R&D-focused.",
                    ],
                    recommended_choice=(
                        "AI for workflows today; hybrid Quantum for pilots."
                    ),
                ),
                CriticalityComparisonRow(
                    criticality_level="High Criticality",
                    suitable_use_cases=(
                        "Clinical decision support, molecular simulation"
                    ),
                    ai_strengths_and_limitations=(
                        "Assists expert review; requires strict oversight."
                    ),
                    quantum_strengths_and_limitations=(
                        "Promising for chemistry/crypto; not fault-tolerant."
                    ),
                    five_comparison_points=[
                        "Auditability: AI gives rationale; NISQ is noisy.",
                        "Tolerance: High stakes need deterministic checks.",
                        "Specialty: AI aids triage; Quantum aids chemistry.",
                        "Governance: AI rules exist; Quantum is emerging.",
                        "Oversight: Both require expert human validation.",
                    ],
                    recommended_choice=(
                        "Supervised AI for decisions; Quantum for R&D."
                    ),
                ),
            ],
            key_takeaways=[
                "AI is production-ready today across all criticality tiers.",
                "Quantum Computing remains constrained by noisy hardware.",
                "High-criticality tasks demand human accountability.",
                "Hybrid AI + Quantum targets narrow optimization domains.",
            ],
        ),
    }


class Project1UnitTests(unittest.TestCase):
    """Unit tests covering tasks, validation, security, and launcher."""

    def test_exact_three_tasks_registered(self) -> None:
        self.assertEqual(
            list(TASKS.keys()),
            ["ecommerce_automation", "medical_automation", "quantum_vs_ai"],
        )
        self.assertEqual(len(list_tasks()), 3)

    def test_input_validation_rejects_bad_and_null_inputs(self) -> None:
        for bad_args in (
            ("", "test"),
            ("unrelated_task", "test"),
            ("ecommerce_automation", ""),
            ("ecommerce_automation", "   \n\t  "),
            ("ecommerce_automation", 123),
            ("ecommerce_automation", "bad\x00input"),
            ("ecommerce_automation", "x" * (MAX_CONTEXT_LENGTH + 1)),
        ):
            with self.assertRaises(ValidationError):
                validate_task_input(*bad_args)

        spec, normalized = validate_task_input(
            "medical_automation",
            "  radiology   triage  ",
        )
        self.assertEqual(spec.task_id, "medical_automation")
        self.assertEqual(normalized, "radiology triage")

    def test_execution_mode_validation(self) -> None:
        self.assertEqual(validate_execution_mode(None), "live")
        self.assertEqual(validate_execution_mode(""), "live")
        self.assertEqual(validate_execution_mode(" LIVE "), "live")
        self.assertEqual(validate_execution_mode("Demo"), "demo")
        for bad_mode in ("mock", 123):
            with self.assertRaises(ValidationError):
                validate_execution_mode(bad_mode)

    def test_offline_demo_service_produces_valid_task_outputs(self) -> None:
        for task_id, spec in TASKS.items():
            demo_out = run_demo_task(spec, f"Demo check for {task_id}")
            self.assertEqual(demo_out["mode"], "demo")
            self.assertTrue(demo_out["is_demo"])
            self.assertEqual(demo_out["demo_notice"], DEMO_NOTICE)
            validated = spec.schema.model_validate(demo_out["result"])
            self.assertIsNotNone(validated)

    def test_missing_or_whitespace_api_key_raises_error(self) -> None:
        for bad_key in ("", "your_gemini_api_key_here", "AIza bad key"):
            with patch.dict(
                os.environ,
                {"GOOGLE_API_KEY": bad_key, "GEMINI_API_KEY": ""},
                clear=False,
            ):
                with patch(
                    "project1_prompt_automation.gemini_service."
                    "load_environment"
                ):
                    status = get_gemini_status()
                    self.assertFalse(status["configured"])
                    with self.assertRaises(ConfigurationError):
                        create_gemini_llm()

    def test_llm_client_is_cached_per_credentials(self) -> None:
        _build_cached_llm.cache_clear()
        with patch.dict(
            os.environ,
            {
                "GOOGLE_API_KEY": "AIzaSyDummyCacheKey0001",
                "GEMINI_MODEL": "gemini-2.5-flash",
            },
            clear=False,
        ):
            with patch(
                "project1_prompt_automation.gemini_service.load_environment"
            ):
                first = create_gemini_llm(temperature=0.2)
                second = create_gemini_llm(temperature=0.2)
                self.assertIs(first, second)
                self.assertEqual(first.temperature, 0.2)
                self.assertEqual(getattr(first, "thinking_level", None), "low")
        _build_cached_llm.cache_clear()

    def test_pydantic_schemas_bind_with_langchain_google_genai(self) -> None:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key="dummy-test-key",
        )
        for spec in TASKS.values():
            chain = spec.prompt | llm.with_structured_output(spec.schema)
            self.assertIsNotNone(chain)

    def test_chain_execution_all_three_tasks_mocked(self) -> None:
        fake_llm = _FakeStructuredLLM(sample_structured_responses())

        r1 = run_prompt_task(
            "ecommerce_automation",
            "Evaluate order triage and return screening",
            llm_factory=lambda: fake_llm,
        )
        self.assertEqual(r1["task_id"], "ecommerce_automation")
        self.assertTrue(r1["result"]["feasibility_points"])
        self.assertTrue(r1["result"]["benefits"])
        self.assertTrue(r1["result"]["risks"])
        self.assertTrue(r1["result"]["mitigations"])

        r2 = run_prompt_task(
            "medical_automation",
            "Evaluate radiology triage decision support",
            llm_factory=lambda: fake_llm,
        )
        self.assertEqual(len(r2["result"]["pros"]), 5)
        self.assertEqual(len(r2["result"]["cons"]), 5)
        self.assertIn(
            "decision support",
            r2["result"]["human_oversight_notice"].lower(),
        )

        r3 = run_prompt_task(
            "quantum_vs_ai",
            "Compare compute strategies by criticality",
            llm_factory=lambda: fake_llm,
        )
        comparisons = r3["result"]["comparisons"]
        self.assertEqual(
            [row["criticality_level"] for row in comparisons],
            ["Low Criticality", "Medium Criticality", "High Criticality"],
        )
        for row in comparisons:
            self.assertEqual(len(row["five_comparison_points"]), 5)

    def test_empty_structured_output_raises_service_error(self) -> None:
        empty_llm = _FakeStructuredLLM(
            {
                EcommerceAutomationOutput: None,
                MedicalAutomationOutput: None,
                QuantumVsAIOutput: None,
            }
        )
        with self.assertRaises(GeminiServiceError):
            run_prompt_task(
                "ecommerce_automation",
                "Evaluate order triage",
                llm_factory=lambda: empty_llm,
            )

    def test_combined_prefix_mount_compatibility(self) -> None:
        combined = Flask(__name__)

        @combined.route("/")
        def combined_dashboard():
            return "hub"

        combined.register_blueprint(
            prompt_automation_bp,
            url_prefix="/prompt-automation",
        )
        client = combined.test_client()
        with client.get("/prompt-automation/") as resp:
            self.assertEqual(resp.status_code, 200)
        with client.get("/prompt-automation/static/style.css") as resp:
            self.assertEqual(resp.status_code, 200)
        with client.get("/prompt-automation/static/script.js") as resp:
            self.assertEqual(resp.status_code, 200)
        status_json = client.get("/prompt-automation/api/status").get_json()
        self.assertTrue(status_json["is_combined"])

    def test_open_browser_skips_duplicate_when_port_open(self) -> None:
        with patch(
            "project1_prompt_automation.app._is_port_open",
            return_value=True,
        ):
            with patch(
                "project1_prompt_automation.app.webbrowser.open"
            ) as mock_open:
                exit_code = app_main(["--open-browser"])
                self.assertEqual(exit_code, 0)
                mock_open.assert_called_once_with("http://127.0.0.1:5001/")


if __name__ == "__main__":
    unittest.main()
