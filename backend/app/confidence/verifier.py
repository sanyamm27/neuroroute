"""Evidence-grounded answer verification using the existing LLMClient abstraction."""

import json
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from app.executor.prompts import format_rag_context
from app.llm.base import LLMClient

VERIFIER_SYSTEM_PROMPT = (
    "You are an evidence-grounding verifier. Check whether the Candidate Answer is "
    "adequately supported ONLY by the Provided Evidence (retrieved context passages "
    "and/or exact tool outputs). Do NOT rely on outside knowledge, and NEVER claim "
    "factual correctness is established when external evidence is absent or insufficient. "
    "Respond ONLY with a single JSON object using this schema:\n"
    '{"verdict": "supported" | "partially_supported" | "insufficient_evidence" | '
    '"contradicted" | "unverified", "supported": true | false, '
    '"confidence": <float 0.0 to 1.0>, "reason": "<brief explanation>"}'
)

VERIFIER_USER_TEMPLATE = (
    "Question: {question}\n\n"
    "Candidate Answer: {answer}\n\n"
    "Retrieved Evidence:\n{retrieved_block}\n\n"
    "Tool Evidence:\n{tool_block}"
)

_VALID_VERDICTS = {
    "supported",
    "partially_supported",
    "insufficient_evidence",
    "contradicted",
    "unverified",
}


class VerificationResult(BaseModel):
    """Structured result from verification of a generated answer against evidence."""

    status: Literal[
        "completed",
        "skipped_no_evidence",
        "unavailable",
        "malformed",
        "error",
    ]
    verdict: Literal[
        "supported",
        "partially_supported",
        "insufficient_evidence",
        "contradicted",
        "unverified",
    ]
    supported: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence_types: list[str] = Field(default_factory=list)
    reason: str
    model: Optional[str] = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost: float = Field(default=0.0, ge=0.0)
    error: Optional[str] = None


def build_verification_prompt(
    question: str,
    answer: str,
    passages: Optional[list[dict[str, Any]]] = None,
    tool_results: Optional[list[str]] = None,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for the verifier LLM."""
    retrieved_block = (
        format_rag_context(passages) if passages else "None"
    )
    tool_block = "\n".join(tool_results) if tool_results else "None"
    user_prompt = VERIFIER_USER_TEMPLATE.format(
        question=question,
        answer=answer,
        retrieved_block=retrieved_block,
        tool_block=tool_block,
    )
    return VERIFIER_SYSTEM_PROMPT, user_prompt


def _extract_json_object(raw_text: str) -> Optional[dict[str, Any]]:
    """Parse a JSON object from raw LLM output, tolerating markdown code fences."""
    cleaned = raw_text.strip()
    if not cleaned:
        return None

    # Strip optional ```json ... ``` or ``` ... ``` wrapper.
    fence_match = re.match(
        r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.IGNORECASE | re.DOTALL
    )
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    # Fallback: try outermost {...} span if short preamble/postamble was included.
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def parse_verification_output(
    raw_text: str,
    *,
    has_external_evidence: bool,
    evidence_types: list[str],
    model: Optional[str] = None,
    latency_ms: float = 0.0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost: float = 0.0,
) -> VerificationResult:
    """Parse and validate raw verifier LLM output into a VerificationResult."""
    payload = _extract_json_object(raw_text)
    if payload is None or "verdict" not in payload:
        return VerificationResult(
            status="malformed",
            verdict="unverified",
            supported=False,
            confidence=0.25,
            evidence_types=evidence_types,
            reason="Verifier returned malformed output (expected JSON object with 'verdict').",
            model=model,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
            error="malformed verifier output",
        )

    raw_verdict = str(payload["verdict"]).strip().lower()
    if raw_verdict not in _VALID_VERDICTS:
        return VerificationResult(
            status="malformed",
            verdict="unverified",
            supported=False,
            confidence=0.25,
            evidence_types=evidence_types,
            reason=f"Verifier returned unknown verdict {raw_verdict!r}.",
            model=model,
            latency_ms=latency_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
            error=f"invalid verifier verdict: {raw_verdict}",
        )

    raw_supported = payload.get("supported")
    if isinstance(raw_supported, bool):
        supported = raw_supported
    else:
        supported = raw_verdict == "supported"

    try:
        raw_conf = float(payload.get("confidence", 0.5 if supported else 0.25))
    except (TypeError, ValueError):
        raw_conf = 0.5 if supported else 0.25
    confidence = max(0.0, min(1.0, raw_conf))
    reason = str(payload.get("reason") or f"Verifier verdict: {raw_verdict}.").strip()

    # Guardrail: never claim external support/factual proof without external evidence.
    if not has_external_evidence and (raw_verdict == "supported" or supported):
        raw_verdict = "unverified"
        supported = False
        confidence = min(confidence, 0.45)
        reason = (
            "No external retrieval or tool evidence was provided; factual correctness "
            "cannot be established. " + reason
        ).strip()

    return VerificationResult(
        status="completed",
        verdict=raw_verdict,  # type: ignore[arg-type]
        supported=supported,
        confidence=confidence,
        evidence_types=evidence_types,
        reason=reason,
        model=model,
        latency_ms=latency_ms,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost=cost,
        error=None,
    )


def verify_answer(
    *,
    question: str,
    answer: str,
    client: Optional[LLMClient] = None,
    passages: Optional[list[dict[str, Any]]] = None,
    tool_results: Optional[list[str]] = None,
    max_tokens: int = 256,
    temperature: float = 0.0,
    allow_without_evidence: bool = False,
) -> VerificationResult:
    """Assess whether an answer is supported by available execution evidence."""
    valid_passages = [p for p in (passages or []) if isinstance(p, dict) and p.get("text")]
    valid_tools = [t for t in (tool_results or []) if str(t).strip()]

    evidence_types: list[str] = []
    if valid_passages:
        evidence_types.append("retrieval")
    if valid_tools:
        evidence_types.append("tool")
    has_external_evidence = bool(evidence_types)

    if not answer.strip():
        return VerificationResult(
            status="skipped_no_evidence",
            verdict="unverified",
            supported=False,
            confidence=0.0,
            evidence_types=evidence_types,
            reason="Candidate answer is empty; verification skipped.",
            error=None,
        )

    if not has_external_evidence and not allow_without_evidence:
        return VerificationResult(
            status="skipped_no_evidence",
            verdict="unverified",
            supported=False,
            confidence=0.35,
            evidence_types=[],
            reason=(
                "No retrieval or tool evidence available to verify against; skipped "
                "verifier LLM call and cannot establish factual correctness."
            ),
            error=None,
        )

    if client is None:
        return VerificationResult(
            status="unavailable",
            verdict="unverified",
            supported=False,
            confidence=0.25,
            evidence_types=evidence_types,
            reason="Verifier LLM client is unavailable.",
            error="verifier client unavailable",
        )

    system_prompt, user_prompt = build_verification_prompt(
        question=question,
        answer=answer,
        passages=valid_passages or None,
        tool_results=valid_tools or None,
    )
    response = client.generate(
        prompt=user_prompt,
        system=system_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
    )

    if response.error is not None:
        return VerificationResult(
            status="unavailable",
            verdict="unverified",
            supported=False,
            confidence=0.25,
            evidence_types=evidence_types,
            reason=f"Verifier execution failed: {response.error}",
            model=response.model,
            latency_ms=response.latency_ms,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cost=response.cost,
            error=response.error,
        )

    return parse_verification_output(
        response.text,
        has_external_evidence=has_external_evidence,
        evidence_types=evidence_types,
        model=response.model,
        latency_ms=response.latency_ms,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        cost=response.cost,
    )
