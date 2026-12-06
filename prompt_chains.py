"""LangChain prompt templates, Pydantic schemas, and chains for Project 1.

Implements strictly the three hackathon prompt automation tasks:
1. Ecommerce Automation: feasibility, benefits, risks, and mitigations.
2. Medical Domain Automation: 5 advantages, 5 disadvantages, risks, and
   mitigations with human oversight, patient safety, privacy, and AI strictly
   as decision support.
3. AI vs Quantum Computing: Low, Medium, and High criticality comparison with
   5 meaningful comparison points per tier, strengths, limits, and use cases.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from pydantic import ValidationError as PydanticValidationError

from .gemini_service import (
    GeminiServiceError,
    create_gemini_llm,
    invoke_structured_chain,
)

MAX_CONTEXT_LENGTH = 2000
VALID_MODES = ("live", "demo")


class ValidationError(ValueError):
    """Raised when user-supplied task, mode, or prompt fails validation."""


# ---------------------------------------------------------------------------
# Pydantic Structured Output Schemas (Pydantic v2 + Gemini json_schema)
# ---------------------------------------------------------------------------


class EcommerceAutomationOutput(BaseModel):
    """Structured output for Task 1: Ecommerce automation."""

    summary: str = Field(
        description=(
            "Concise 2-3 sentence overview of medium-criticality ecommerce "
            "automation."
        )
    )
    feasibility_rating: str = Field(
        description=(
            "Overall feasibility level (e.g., 'High', 'Moderate-High') with "
            "a brief qualifier."
        )
    )
    feasibility_points: list[str] = Field(
        description=(
            "4 to 5 concise bullet points explaining technical and "
            "operational feasibility."
        )
    )
    benefits: list[str] = Field(
        description=(
            "4 to 5 concrete business and customer-experience benefits."
        )
    )
    risks: list[str] = Field(
        description=(
            "4 to 5 concise bullet points identifying operational, "
            "customer-experience, and data risks."
        )
    )
    mitigations: list[str] = Field(
        description=(
            "4 to 5 concrete mitigation bullet points corresponding to the "
            "identified risks."
        )
    )


class MedicalAutomationOutput(BaseModel):
    """Structured output for Task 2: Medical high-criticality automation."""

    human_oversight_notice: str = Field(
        description=(
            "Explicit safety statement emphasizing human clinician "
            "supervision, patient safety, privacy protection, and AI strictly "
            "as decision support—never autonomous diagnosis or treatment."
        )
    )
    pros: list[str] = Field(
        description=(
            "Exactly 5 concise advantages of AI-assisted medical "
            "decision-support workflows."
        )
    )
    cons: list[str] = Field(
        description=(
            "Exactly 5 concise disadvantages and limitations of medical "
            "automation."
        )
    )
    risks: list[str] = Field(
        description=(
            "4 to 5 high-criticality risks covering patient safety, bias, "
            "privacy, and accountability."
        )
    )
    mitigations: list[str] = Field(
        description=(
            "4 to 5 concrete mitigations emphasizing human-in-the-loop "
            "sign-off, regulatory compliance, patient data privacy, and "
            "fail-safe clinical governance."
        )
    )


class CriticalityComparisonRow(BaseModel):
    """Comparison details for one criticality tier (AI vs Quantum)."""

    criticality_level: str = Field(
        description=(
            "One of: 'Low Criticality', 'Medium Criticality', or "
            "'High Criticality'."
        )
    )
    suitable_use_cases: str = Field(
        description=(
            "Representative suitable real-world applications at this "
            "criticality tier."
        )
    )
    ai_strengths_and_limitations: str = Field(
        description=(
            "Key strengths and limitations of AI at this criticality level."
        )
    )
    quantum_strengths_and_limitations: str = Field(
        description=(
            "Key strengths and limitations of Quantum Computing at this "
            "criticality level."
        )
    )
    five_comparison_points: list[str] = Field(
        description=(
            "Exactly 5 meaningful comparison points contrasting AI vs "
            "Quantum Computing at this tier (covering readiness, accuracy, "
            "speed/scale, explainability, and cost/governance)."
        )
    )
    recommended_choice: str = Field(
        description=(
            "Practical recommendation (AI, Quantum, or Hybrid) and concise "
            "rationale."
        )
    )


class QuantumVsAIOutput(BaseModel):
    """Structured output for Task 3: AI vs Quantum Computing comparison."""

    overview: str = Field(
        description=(
            "Concise 2-3 sentence summary comparing AI and Quantum Computing "
            "across task criticality levels."
        )
    )
    comparisons: list[CriticalityComparisonRow] = Field(
        description=(
            "Exactly 3 rows covering Low Criticality, Medium Criticality, "
            "and High Criticality in order."
        )
    )
    key_takeaways: list[str] = Field(
        description=(
            "4 to 5 concise comparison takeaways summarizing readiness, "
            "strengths, limitations, and governance."
        )
    )


# ---------------------------------------------------------------------------
# LangChain ChatPromptTemplates for the Exact 3 Hackathon Tasks
# ---------------------------------------------------------------------------

_ECOMMERCE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a senior AI solutions architect evaluating ecommerce "
            "automation. Focus strictly on medium-criticality ecommerce "
            "workflows (such as customer support triage, order routing, "
            "catalog tagging, inventory alerts, and standard return "
            "pre-checks) where errors affect revenue or customer trust but "
            "are reversible with guardrails. Keep every bullet crisp, "
            "practical, and free of fluff.",
        ),
        (
            "human",
            "Task: Analyze Ecommerce medium-criticality automation covering "
            "feasibility, benefits, risks, and mitigation strategies.\n"
            "User prompt / scenario: {focus_context}\n\n"
            "Provide:\n"
            "- A concise summary and feasibility rating\n"
            "- 4 to 5 feasibility bullet points\n"
            "- 4 to 5 concrete benefits\n"
            "- 4 to 5 specific risks\n"
            "- 4 to 5 concrete mitigation strategies",
        ),
    ]
)

_MEDICAL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a clinical AI safety and healthcare systems specialist "
            "evaluating high-criticality medical domain automation. You MUST "
            "clearly emphasize:\n"
            "1. Mandatory human clinician supervision and final sign-off.\n"
            "2. Patient safety as the non-negotiable priority.\n"
            "3. Strict patient data privacy and regulatory compliance "
            "(e.g., HIPAA/GDPR).\n"
            "4. AI operates strictly as decision support—never autonomous "
            "diagnosis or treatment.",
        ),
        (
            "human",
            "Task: Analyze Medical high-criticality automation covering "
            "exactly 5 advantages, 5 disadvantages, risks, and mitigation "
            "strategies.\n"
            "User prompt / scenario: {focus_context}\n\n"
            "Requirements:\n"
            "- Include a clear human oversight, patient safety, and privacy "
            "notice\n"
            "- Provide EXACTLY 5 advantages (pros)\n"
            "- Provide EXACTLY 5 disadvantages (cons)\n"
            "- Provide 4 to 5 critical risks (patient safety, bias, privacy, "
            "liability)\n"
            "- Provide 4 to 5 concrete mitigations centered on human "
            "supervision, privacy, and decision-support boundaries",
        ),
    ]
)

_QUANTUM_VS_AI_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an enterprise technology strategist comparing Artificial "
            "Intelligence and Quantum Computing across low, medium, and "
            "high-criticality applications. Be realistic about current "
            "quantum hardware limits (NISQ era, error rates, specialized "
            "optimization/simulation niches) versus mature classical AI/ML, "
            "strengths, limitations, suitable use cases, and "
            "safety/auditability requirements.",
        ),
        (
            "human",
            "Task: Compare AI vs Quantum Computing for Low, Medium, and High "
            "criticality applications.\n"
            "User prompt / scenario: {focus_context}\n\n"
            "Requirements:\n"
            "- Provide a concise overview\n"
            "- Provide EXACTLY 3 tiers in order: 'Low Criticality', "
            "'Medium Criticality', and 'High Criticality'\n"
            "- For EACH tier, explain suitable use cases, AI strengths & "
            "limitations, Quantum strengths & limitations,\n"
            "- Include a recommended choice and EXACTLY 5 meaningful "
            "comparison points contrasting AI vs Quantum Computing\n"
            "- Provide 4 to 5 key comparison takeaways.",
        ),
    ]
)


@dataclass(frozen=True)
class TaskSpec:
    """Metadata and LangChain wiring for one prompt automation task."""

    task_id: str
    number: int
    dropdown_label: str
    title: str
    criticality: str
    description: str
    sample_prompt: str
    prompt: ChatPromptTemplate
    schema: type[BaseModel]


TASKS: dict[str, TaskSpec] = {
    "ecommerce_automation": TaskSpec(
        task_id="ecommerce_automation",
        number=1,
        dropdown_label="Task 1 — Ecommerce Automation",
        title="Ecommerce Medium-Criticality Automation",
        criticality="Medium Criticality",
        description=(
            "Feasibility, benefits, operational risks, and mitigation "
            "strategies for medium-criticality ecommerce workflows."
        ),
        sample_prompt=(
            "Analyze feasibility, benefits, risks, and mitigation strategies "
            "for automating order support triage, catalog tagging, and "
            "standard return pre-screening in a mid-sized ecommerce store."
        ),
        prompt=_ECOMMERCE_PROMPT,
        schema=EcommerceAutomationOutput,
    ),
    "medical_automation": TaskSpec(
        task_id="medical_automation",
        number=2,
        dropdown_label="Task 2 — Medical Domain Automation",
        title="Medical High-Criticality Automation",
        criticality="High Criticality",
        description=(
            "5 advantages, 5 disadvantages, risks, and mitigations—"
            "emphasizing human oversight, patient safety, privacy, and AI "
            "strictly as decision support."
        ),
        sample_prompt=(
            "Evaluate AI-assisted clinical documentation and radiology triage "
            "decision support under mandatory physician supervision, "
            "highlighting 5 advantages, 5 disadvantages, safety/privacy "
            "risks, and mitigations."
        ),
        prompt=_MEDICAL_PROMPT,
        schema=MedicalAutomationOutput,
    ),
    "quantum_vs_ai": TaskSpec(
        task_id="quantum_vs_ai",
        number=3,
        dropdown_label="Task 3 — AI vs Quantum Computing",
        title="AI vs Quantum Computing by Criticality",
        criticality="Low / Medium / High",
        description=(
            "Compares Low, Medium, and High criticality applications with 5 "
            "comparison points per tier, strengths, limitations, and suitable "
            "use cases."
        ),
        sample_prompt=(
            "Compare AI vs Quantum Computing across low-criticality content "
            "tasks, medium-criticality logistics optimization, and "
            "high-criticality clinical/financial workloads with 5 comparison "
            "points per tier."
        ),
        prompt=_QUANTUM_VS_AI_PROMPT,
        schema=QuantumVsAIOutput,
    ),
}

# Precompute immutable task metadata once instead of rebuilding per request.
_TASK_SUMMARIES: tuple[dict[str, str | int], ...] = tuple(
    {
        "task_id": spec.task_id,
        "number": spec.number,
        "dropdown_label": spec.dropdown_label,
        "title": spec.title,
        "criticality": spec.criticality,
        "description": spec.description,
        "sample_prompt": spec.sample_prompt,
    }
    for spec in TASKS.values()
)


def list_tasks() -> list[dict[str, str | int]]:
    """Return UI-friendly metadata for the three exact challenge tasks."""
    return [dict(item) for item in _TASK_SUMMARIES]


def validate_execution_mode(mode: Any) -> str:
    """Validate and normalize the execution mode (`live` or `demo`)."""
    if mode is None:
        return "live"
    if not isinstance(mode, str):
        raise ValidationError(
            "Execution 'mode' must be a string ('live' or 'demo')."
        )

    cleaned = mode.strip().lower()
    if not cleaned:
        return "live"
    if cleaned not in VALID_MODES:
        raise ValidationError(
            f"Unsupported execution mode '{cleaned}'. Choose 'live' or 'demo'."
        )
    return cleaned


def validate_task_input(
    task_id: Any,
    focus_context: Any,
) -> tuple[TaskSpec, str]:
    """Validate task selection and prompt text before invoking execution.

    Args:
        task_id: Identifier matching one of the keys in `TASKS`.
        focus_context: Non-empty user prompt or scenario string.

    Returns:
        Tuple of `(TaskSpec, normalized_prompt_text)`.

    Raises:
        ValidationError: If `task_id` is invalid or `focus_context` is empty,
            not a string, contains null bytes, or exceeds `MAX_CONTEXT_LENGTH`.
    """
    if not isinstance(task_id, str) or not task_id.strip():
        raise ValidationError(
            "Missing 'task_id'. Select one of the three challenge tasks."
        )

    cleaned_id = task_id.strip()
    if cleaned_id not in TASKS:
        valid_ids = ", ".join(TASKS.keys())
        raise ValidationError(
            f"Unsupported task_id '{cleaned_id}'. Must be one of: {valid_ids}."
        )

    if not isinstance(focus_context, str):
        raise ValidationError("Prompt / scenario input must be a text string.")

    if "\x00" in focus_context:
        raise ValidationError(
            "Prompt / scenario input contains invalid control characters."
        )

    cleaned_context = " ".join(focus_context.strip().split())
    if not cleaned_context:
        raise ValidationError(
            "Please enter a prompt or describe your scenario before "
            "generating a response."
        )

    if len(cleaned_context) > MAX_CONTEXT_LENGTH:
        raise ValidationError(
            f"Prompt input is too long ({len(cleaned_context)} chars). "
            f"Maximum allowed length is {MAX_CONTEXT_LENGTH} characters."
        )

    return TASKS[cleaned_id], cleaned_context


def run_prompt_task(
    task_id: str,
    focus_context: str,
    mode: str = "live",
    llm_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Execute either Live Gemini Mode or Offline Demo Mode for one task.

    Args:
        task_id: Selected challenge task identifier.
        focus_context: User prompt or scenario text.
        mode: Execution mode (`"live"` for Gemini, `"demo"` for offline).
        llm_factory: Optional callable returning an LLM double for testing.

    Returns:
        Response dictionary containing task metadata, mode flags, normalized
        prompt, and validated structured output under `"result"`.

    Raises:
        ValidationError: If inputs or mode fail validation.
        ConfigurationError: If live Gemini credentials are missing.
        GeminiServiceError: If Gemini fails or returns malformed output.
    """
    spec, normalized_context = validate_task_input(task_id, focus_context)
    normalized_mode = validate_execution_mode(mode)

    if normalized_mode == "demo":
        from .demo_service import run_demo_task

        return run_demo_task(spec, normalized_context)

    factory = llm_factory or create_gemini_llm
    llm = factory()

    # Bind the Pydantic schema for native JSON-schema structured output.
    structured_llm = llm.with_structured_output(spec.schema)
    chain = spec.prompt | structured_llm

    result = invoke_structured_chain(
        chain, {"focus_context": normalized_context}
    )

    if isinstance(result, spec.schema):
        result_data = result.model_dump()
    elif isinstance(result, dict):
        try:
            result_data = spec.schema.model_validate(result).model_dump()
        except PydanticValidationError as exc:
            raise GeminiServiceError(
                "Gemini returned an incomplete structured response. "
                "Please try again.",
                error_code="invalid_model_output",
            ) from exc
    else:
        raise GeminiServiceError(
            "Gemini returned an unexpected structured response. "
            "Please try again.",
            error_code="invalid_model_output",
        )

    return {
        "task_id": spec.task_id,
        "title": spec.title,
        "criticality": spec.criticality,
        "prompt": normalized_context,
        "focus_context": normalized_context,
        "mode": "live",
        "is_demo": False,
        "result": result_data,
    }
