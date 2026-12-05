"""Independent unit and Flask integration tests for Project 1."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from flask import Flask
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI

SUITE_ROOT = Path(__file__).resolve().parent.parent.parent
if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

from project1_prompt_automation.app import create_app, main as app_main  # noqa: E402
from project1_prompt_automation.blueprint import prompt_automation_bp  # noqa: E402
from project1_prompt_automation.gemini_service import (  # noqa: E402
    ConfigurationError,
    GeminiServiceError,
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
    run_prompt_task,
    validate_task_input,
)


class _FakeStructuredLLM:
    """Minimal LLM double supporting LangChain's `with_structured_output`."""

    def __init__(self, response_map: dict[type, object]) -> None:
        self._response_map = response_map

    def with_structured_output(self, schema: type) -> RunnableLambda:
        payload = self._response_map[schema]
        return RunnableLambda(lambda _prompt_value: payload)


def _sample_responses() -> dict[type, object]:
    return {
        EcommerceAutomationOutput: EcommerceAutomationOutput(
            summary="Medium-criticality ecommerce workflows are strong automation candidates with guardrails.",
            feasibility_rating="High (with deterministic validation)",
            feasibility_points=[
                "Order triage and FAQ routing fit mature LLM classification.",
                "Catalog tagging integrates cleanly with existing PIM APIs.",
                "Inventory low-stock alerts rely on structured thresholds.",
                "Standard return pre-checks can follow explicit policy rules.",
            ],
            benefits=[
                "Faster customer response times across peak shopping periods.",
                "Consistent product taxonomy and reduced manual tagging effort.",
                "Lower support triage cost while preserving human escalation.",
                "Higher return-workflow throughput with standardized policy checks.",
            ],
            risks=[
                "Hallucinated refund eligibility can erode customer trust.",
                "Stale inventory feeds may trigger inaccurate stock promises.",
                "Prompt injection via customer ticket text.",
                "Edge-case pricing or promo conflicts.",
            ],
            mitigations=[
                "Enforce deterministic database checks before any refund action.",
                "Require human approval above a dollar threshold.",
                "Sanitize user text and isolate system instructions.",
                "Log every automated decision for audit and rollback.",
            ],
        ),
        MedicalAutomationOutput: MedicalAutomationOutput(
            human_oversight_notice=(
                "AI serves strictly as clinical decision support under licensed human supervision, "
                "prioritizing patient safety and privacy rather than autonomous diagnosis or treatment."
            ),
            pros=[
                "Reduces clinician charting and documentation burden.",
                "Highlights urgent imaging or lab flags for faster human review.",
                "Summarizes complex longitudinal patient records.",
                "Standardizes guideline checklists for clinicians.",
                "Supports multilingual patient education under clinician approval.",
            ],
            cons=[
                "Cannot replace clinical judgment or physical examination.",
                "Performance degrades on rare or underrepresented populations.",
                "High regulatory and validation burden before deployment.",
                "Risk of automation bias if clinicians over-trust outputs.",
                "Requires continuous post-deployment monitoring.",
            ],
            risks=[
                "Incorrect triage priority could delay critical patient care.",
                "Protected health information (PHI) exposure if privacy controls fail.",
                "Demographic bias across patient cohorts.",
                "Unclear medico-legal accountability without strict sign-off.",
            ],
            mitigations=[
                "Mandate licensed clinician sign-off on every clinical recommendation.",
                "Enforce HIPAA/GDPR encryption, access controls, and data minimization.",
                "Display uncertainty indicators and source evidence.",
                "Conduct prospective clinical validation and continuous safety audits.",
            ],
        ),
        QuantumVsAIOutput: QuantumVsAIOutput(
            overview="Classical AI dominates today across criticality tiers, while Quantum Computing remains niche.",
            comparisons=[
                CriticalityComparisonRow(
                    criticality_level="Low Criticality",
                    suitable_use_cases="Content drafting, product recommendations, basic catalog tagging",
                    ai_strengths_and_limitations="Mature, fast, low-cost; limited mainly by prompt quality.",
                    quantum_strengths_and_limitations="High hardware overhead and noise; no practical advantage here.",
                    five_comparison_points=[
                        "Readiness: AI is production-ready today; Quantum is experimental.",
                        "Cost: AI runs cheaply on standard cloud/GPU; Quantum access is costly.",
                        "Latency: AI returns sub-second to few-second results; Quantum queues add delay.",
                        "Accuracy: AI handles fuzzy language tasks well; Quantum adds no value to text.",
                        "Tooling: AI ecosystems are mature; Quantum lacks turnkey low-criticality tooling.",
                    ],
                    recommended_choice="AI — immediate ROI and simple deployment.",
                ),
                CriticalityComparisonRow(
                    criticality_level="Medium Criticality",
                    suitable_use_cases="Supply-chain routing, demand forecasting, customer support triage",
                    ai_strengths_and_limitations="Strong pattern recognition; needs guardrails against drift.",
                    quantum_strengths_and_limitations="Promising for narrow combinatorial optimization; NISQ noise limits scale.",
                    five_comparison_points=[
                        "Problem Fit: AI excels at unstructured tickets; Quantum targets NP-hard routing.",
                        "Scalability: AI scales horizontally today; Quantum qubit counts remain constrained.",
                        "Reliability: AI error rates are manageable with checks; Quantum suffers gate noise.",
                        "Integration: AI connects easily via REST APIs; Quantum requires hybrid orchestration.",
                        "ROI Horizon: AI delivers near-term savings; Quantum remains R&D benchmarking.",
                    ],
                    recommended_choice="AI for workflows today; hybrid Quantum only for R&D optimization pilots.",
                ),
                CriticalityComparisonRow(
                    criticality_level="High Criticality",
                    suitable_use_cases="Clinical decision support, financial risk, molecular simulation & cryptography",
                    ai_strengths_and_limitations="Accelerates human review; requires strict explainability and oversight.",
                    quantum_strengths_and_limitations="Strong theoretical fit for quantum chemistry & post-quantum crypto; not fault-tolerant yet.",
                    five_comparison_points=[
                        "Safety & Auditability: Supervised AI offers traceable rationale; NISQ outputs are noisy.",
                        "Error Tolerance: High-criticality demands deterministic checks; Quantum lacks full fault tolerance.",
                        "Domain Specialty: AI supports clinical/risk triage; Quantum advances molecular simulation.",
                        "Regulatory Maturity: AI governance frameworks exist; Quantum standards are emerging.",
                        "Human Oversight: Both require expert validation before high-stakes execution.",
                    ],
                    recommended_choice="Human-supervised AI for decision support; Quantum for specialized simulation/crypto R&D.",
                ),
            ],
            key_takeaways=[
                "AI is production-ready today across all three criticality levels with proper governance.",
                "Quantum Computing remains specialized and constrained by noisy hardware.",
                "High-criticality tasks require human accountability and explainability regardless of compute.",
                "Hybrid AI + Quantum architectures are emerging for narrow optimization and simulation domains.",
            ],
        ),
    }


class Project1Tests(unittest.TestCase):
    """Independent unit and integration tests for Project 1 (mocked LLM)."""

    def test_exact_three_tasks_registered(self) -> None:
        self.assertEqual(
            list(TASKS.keys()),
            ["ecommerce_automation", "medical_automation", "quantum_vs_ai"],
        )

    def test_input_validation_rejects_empty_and_invalid(self) -> None:
        with self.assertRaises(ValidationError):
            validate_task_input("", "test")
        with self.assertRaises(ValidationError):
            validate_task_input("unrelated_task", "test")
        with self.assertRaises(ValidationError):
            validate_task_input("ecommerce_automation", "")
        with self.assertRaises(ValidationError):
            validate_task_input("ecommerce_automation", "   \n\t  ")
        with self.assertRaises(ValidationError):
            validate_task_input("ecommerce_automation", "x" * (MAX_CONTEXT_LENGTH + 1))

        spec, normalized = validate_task_input("medical_automation", "  radiology   triage  ")
        self.assertEqual(spec.task_id, "medical_automation")
        self.assertEqual(normalized, "radiology triage")

    def test_missing_api_key_raises_configuration_error(self) -> None:
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "", "GEMINI_API_KEY": ""}, clear=False):
            with patch("project1_prompt_automation.gemini_service.load_environment"):
                status = get_gemini_status()
                self.assertFalse(status["configured"])
                with self.assertRaises(ConfigurationError):
                    create_gemini_llm()

    def test_pydantic_schemas_bind_with_langchain_google_genai(self) -> None:
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key="dummy-test-key")
        for spec in TASKS.values():
            chain = spec.prompt | llm.with_structured_output(spec.schema)
            self.assertIsNotNone(chain)

    def test_chain_execution_all_three_tasks_mocked(self) -> None:
        fake_llm = _FakeStructuredLLM(_sample_responses())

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
        self.assertIn("decision support", r2["result"]["human_oversight_notice"].lower())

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

    def test_standalone_html_and_flask_routes(self) -> None:
        app = create_app()
        client = app.test_client()

        with client.get("/") as home:
            self.assertEqual(home.status_code, 200)
            html = home.get_data(as_text=True)

        # Must be pure HTML5 with zero Jinja syntax
        self.assertNotIn("{{", html)
        self.assertNotIn("{%", html)
        self.assertIn('href="static/style.css"', html)
        self.assertIn('src="static/script.js"', html)
        self.assertIn("AI Prompt Automation Studio", html)
        self.assertIn("Gemini AI + LangChain", html)
        self.assertIn("Task 1 — Ecommerce Automation", html)
        self.assertIn("Task 2 — Medical Domain Automation", html)
        self.assertIn("Task 3 — AI vs Quantum Computing", html)

        with client.get("/static/style.css") as css_resp:
            self.assertEqual(css_resp.status_code, 200)
        with client.get("/static/script.js") as js_resp:
            self.assertEqual(js_resp.status_code, 200)

        status_resp = client.get("/api/status")
        self.assertEqual(status_resp.status_code, 200)
        status_json = status_resp.get_json()
        self.assertTrue(status_json["ok"])
        self.assertFalse(status_json["is_combined"])

        # Validation errors
        self.assertEqual(
            client.post("/api/run", data="not json", content_type="text/plain").status_code,
            400,
        )
        self.assertEqual(
            client.post("/api/run", json={"task_id": "invalid_task", "prompt": "valid"}).status_code,
            400,
        )
        empty_prompt = client.post(
            "/api/run", json={"task_id": "ecommerce_automation", "prompt": "   "}
        )
        self.assertEqual(empty_prompt.status_code, 400)

        # Missing API key -> 503 JSON
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "", "GEMINI_API_KEY": ""}, clear=False):
            with patch("project1_prompt_automation.gemini_service.load_environment"):
                missing_key = client.post(
                    "/api/run",
                    json={"task_id": "ecommerce_automation", "prompt": "Analyze order triage"},
                )
                self.assertEqual(missing_key.status_code, 503)
                self.assertFalse(missing_key.get_json()["ok"])

        # Upstream API error -> 502 JSON
        with patch(
            "project1_prompt_automation.prompt_chains.create_gemini_llm",
            side_effect=GeminiServiceError("Upstream API error"),
        ):
            api_err = client.post(
                "/api/run",
                json={"task_id": "ecommerce_automation", "prompt": "Analyze order triage"},
            )
            self.assertEqual(api_err.status_code, 502)
            self.assertEqual(api_err.get_json()["error"], "Upstream API error")

        # All 3 tasks succeed via POST /api/run (mocked LLM)
        fake_llm = _FakeStructuredLLM(_sample_responses())
        with patch(
            "project1_prompt_automation.prompt_chains.create_gemini_llm",
            return_value=fake_llm,
        ):
            for task_id in ("ecommerce_automation", "medical_automation", "quantum_vs_ai"):
                resp = client.post(
                    "/api/run",
                    json={"task_id": task_id, "prompt": f"Scenario for {task_id}"},
                )
                self.assertEqual(resp.status_code, 200)
                payload = resp.get_json()
                self.assertTrue(payload["ok"])
                self.assertEqual(payload["task_id"], task_id)
                self.assertIsInstance(payload["result"], dict)

    def test_combined_prefix_mount_compatibility(self) -> None:
        combined = Flask(__name__)

        @combined.route("/")
        def combined_dashboard():
            return "hub"

        combined.register_blueprint(prompt_automation_bp, url_prefix="/prompt-automation")
        c = combined.test_client()
        with c.get("/prompt-automation/") as r1:
            self.assertEqual(r1.status_code, 200)
        with c.get("/prompt-automation/static/style.css") as r2:
            self.assertEqual(r2.status_code, 200)
        with c.get("/prompt-automation/static/script.js") as r3:
            self.assertEqual(r3.status_code, 200)
        status_json = c.get("/prompt-automation/api/status").get_json()
        self.assertTrue(status_json["is_combined"])

    def test_open_browser_skips_duplicate_server_when_port_already_open(self) -> None:
        with patch("project1_prompt_automation.app._is_port_open", return_value=True):
            with patch("project1_prompt_automation.app.webbrowser.open") as mock_open:
                exit_code = app_main(["--open-browser"])
                self.assertEqual(exit_code, 0)
                mock_open.assert_called_once_with("http://127.0.0.1:5001/")


if __name__ == "__main__":
    unittest.main()
