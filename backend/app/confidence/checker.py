"""Deterministic multi-signal confidence assessment over plan execution evidence."""

import json
import re
from typing import Any, Literal, Optional

from app.confidence.constants import (
    ABSTENTION_CAP,
    ABSTENTION_CONTRACTIONS,
    ABSTENTION_PATTERNS,
    DEFAULT_CONFIDENCE_THRESHOLD,
    FAILED_EXECUTION_CAP,
    HIGH_RISK_NO_EVIDENCE_PENALTY,
    MISSING_RETRIEVAL_CAP,
    NO_EVIDENCE_CAP,
    NO_EVIDENCE_WEIGHTS,
    RETRIEVAL_WEIGHTS,
    STOPWORDS,
    TIER_CONFIDENCE_THRESHOLDS,
    TOOL_FAILURE_CAP,
    TOOL_WEIGHTS,
    UNGROUNDED_TOOL_CAP,
    UNVERIFIED_RETRIEVAL_CAP,
    UNVERIFIED_TOOL_CAP,
    VERIFIED_CAP,
    VERIFIER_CONTRADICTED_CAP,
    VERIFIER_INSUFFICIENT_CAP,
    VERIFIER_PARTIAL_CAP,
    VERIFIER_UNAVAILABLE_CAP,
    VERIFIER_UNAVAILABLE_PENALTY,
    VERIFIER_UNVERIFIED_CAP,
)
from app.confidence.verifier import VerificationResult
from app.schemas import ConfidenceReport, Features, Plan, Query, Step, StepResult

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_DOUBLE_QUOTED_RE = re.compile(r'["“][^"\n”]*["”]')
_SINGLE_QUOTED_RE = re.compile(r"(?<!\w)'[^'\n]+'(?!\w)")
_WHITESPACE_RE = re.compile(r"\s+")
_ABSTENTION_REGEXES: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE) for pattern in ABSTENTION_PATTERNS
)
_CONTRACTION_REGEXES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"\b{re.escape(short)}\b", re.IGNORECASE), expanded)
    for short, expanded in ABSTENTION_CONTRACTIONS
)

_VERDICT_SIGNAL_MAP: dict[str, float] = {
    "supported": 1.0,
    "partially_supported": 0.6,
    "unverified": 0.35,
    "insufficient_evidence": 0.2,
    "contradicted": 0.0,
}


def _tokenize_content(text: str) -> set[str]:
    """Extract lowercase content tokens (digits or >=3-char non-stopwords)."""
    tokens = _TOKEN_RE.findall(text.lower())
    return {
        tok
        for tok in tokens
        if tok not in STOPWORDS and (any(ch.isdigit() for ch in tok) or len(tok) >= 3)
    }


def _normalize_for_abstention(answer: str) -> str:
    """Strip quoted text and expand contractions so meta-refusals match consistently."""
    text = answer.strip().replace("\u2019", "'").replace("\u2018", "'")
    # Ignore quoted passages/error strings so cited text is not misread as model refusal.
    text = _DOUBLE_QUOTED_RE.sub(" ", text)
    text = _SINGLE_QUOTED_RE.sub(" ", text)
    text = text.lower()
    for pattern, expanded in _CONTRACTION_REGEXES:
        text = pattern.sub(expanded, text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def _looks_incomplete_or_abstention(answer: str) -> bool:
    """Return True when unquoted answer text expresses refusal, abstention, or truncation."""
    stripped = answer.strip()
    if not stripped:
        return True
    if stripped.endswith("...") and len(stripped) < 40:
        return True

    normalized = _normalize_for_abstention(stripped)
    if not normalized:
        return False
    return any(regex.search(normalized) for regex in _ABSTENTION_REGEXES)


def _tool_value_grounded(answer: str, tool_outputs: list[str]) -> bool:
    """Return True if a computed calculator value appears in the generated answer."""
    clean_answer = answer.replace(",", "")
    answer_nums = _NUMBER_RE.findall(clean_answer)
    for output in tool_outputs:
        rhs = output.split("=", 1)[-1].strip().replace(",", "")
        rhs_nums = _NUMBER_RE.findall(rhs)
        for target in rhs_nums:
            try:
                target_val = float(target)
            except ValueError:
                continue
            for candidate in answer_nums:
                try:
                    if abs(float(candidate) - target_val) <= 1e-2:
                        return True
                except ValueError:
                    continue
    return False


def _parse_passages(raw_output: str) -> list[dict[str, Any]]:
    """Safely parse retrieve step JSON output into passage dicts."""
    if not raw_output.strip():
        return []
    try:
        parsed = json.loads(raw_output)
        if isinstance(parsed, list):
            return [p for p in parsed if isinstance(p, dict)]
    except json.JSONDecodeError:
        pass
    return []


def _parse_verify_step(result: StepResult) -> Optional[VerificationResult]:
    """Parse VerificationResult JSON from a verify StepResult output if valid."""
    if not result.output.strip():
        return None
    try:
        return VerificationResult.model_validate_json(result.output)
    except Exception:
        return None


def _apply_verifier_adjustment(
    base_score: float,
    vr: Optional[VerificationResult],
    verify_failed: bool,
    signals: dict[str, float],
    reasons: list[str],
) -> tuple[float, bool]:
    """Adjust base confidence using verifier verdict/errors; returns (score, contradicted)."""
    if vr is None and not verify_failed:
        return base_score, False

    signals["verifier_ran"] = 1.0
    if verify_failed or (vr is not None and vr.status in {"unavailable", "malformed", "error"}):
        signals["verifier_supported"] = 0.25
        adjusted = min(VERIFIER_UNAVAILABLE_CAP, max(0.0, base_score - VERIFIER_UNAVAILABLE_PENALTY))
        reasons.append("verifier failed or returned malformed output; confidence capped")
        return adjusted, False

    assert vr is not None
    verdict = vr.verdict
    signals["verifier_supported"] = _VERDICT_SIGNAL_MAP.get(verdict, 0.35)

    if vr.status == "skipped_no_evidence":
        reasons.append("verifier skipped (no external evidence)")
        return min(base_score, VERIFIER_UNVERIFIED_CAP), False

    if verdict == "supported":
        blended = max(0.78, 0.70 * base_score + 0.30 * 1.0)
        reasons.append("verifier marked answer supported by evidence")
        return min(VERIFIED_CAP, blended), False
    if verdict == "partially_supported":
        blended = 0.75 * base_score + 0.25 * 0.6
        reasons.append("verifier marked answer only partially supported")
        return min(VERIFIER_PARTIAL_CAP, blended), False
    if verdict == "insufficient_evidence":
        reasons.append("verifier found insufficient supporting evidence")
        return min(base_score, VERIFIER_INSUFFICIENT_CAP), False
    if verdict == "contradicted":
        reasons.append("verifier found evidence contradicting the answer")
        return min(base_score, VERIFIER_CONTRADICTED_CAP), True

    reasons.append("verifier marked answer unverified")
    return min(base_score, VERIFIER_UNVERIFIED_CAP), False


def resolve_effective_tier(plan: Plan, features: Optional[Features] = None) -> str:
    """Resolve the effective tier for threshold selection from Features and actual Plan steps."""
    if features is None:
        return "default"
    if features.predicted_tier == "high_risk":
        return "high_risk"

    # A retrieval probe hit or escalation promotes an initially "easy" query to retrieval,
    # tool execution, or a stronger model (medium_llm / large_llm); threshold selection
    # must follow the actual executed plan rather than a stale pre-probe tier.
    promoted_by_plan = any(
        step.type in {"retrieve", "tool"}
        or step.component in {"medium_llm", "large_llm"}
        for step in plan.steps
    )
    if features.predicted_tier == "easy" and promoted_by_plan:
        return "moderate"
    return features.predicted_tier


def select_confidence_threshold(
    plan: Plan, features: Optional[Features] = None
) -> tuple[float, str]:
    """Return (threshold, effective_tier) using existing tier threshold constants."""
    effective_tier = resolve_effective_tier(plan, features)
    threshold = TIER_CONFIDENCE_THRESHOLDS.get(
        effective_tier, DEFAULT_CONFIDENCE_THRESHOLD
    )
    return threshold, effective_tier


def evaluate_threshold_decision(
    score: float,
    plan: Plan,
    *,
    features: Optional[Features] = None,
    contradicted: bool = False,
    executed_step_ids: Optional[set[str]] = None,
) -> tuple[Literal["return", "escalate", "stop_low_confidence"], float, str]:
    """Compare score against the plan-aware tier threshold and return (decision, threshold, tier)."""
    threshold, effective_tier = select_confidence_threshold(plan, features)
    used_large = any(
        s.component == "large_llm"
        and (executed_step_ids is None or s.step_id in executed_step_ids)
        for s in plan.steps
    )
    if score >= threshold:
        decision: Literal["return", "escalate", "stop_low_confidence"] = "return"
    elif contradicted and used_large:
        decision = "stop_low_confidence"
    else:
        decision = "escalate"
    return decision, threshold, effective_tier


def assess_confidence(
    query: Query,
    plan: Plan,
    step_results: list[StepResult],
    *,
    final_answer: Optional[str] = None,
    features: Optional[Features] = None,
    verification: Optional[VerificationResult] = None,
) -> ConfidenceReport:
    """Compute an explainable ConfidenceReport from execution steps and evidence."""
    _ = query
    plan_results = [r for r in step_results if r.plan_id == plan.plan_id]
    if not plan_results and step_results:
        plan_results = list(step_results)

    step_by_id: dict[str, Step] = {s.step_id: s for s in plan.steps}
    results_by_step: dict[str, StepResult] = {r.step_id: r for r in plan_results}

    # Resolve candidate answer from caller override or last successful generate step.
    if final_answer is None:
        resolved_answer = ""
        for result in reversed(plan_results):
            step = step_by_id.get(result.step_id)
            if step is not None and step.type == "generate" and result.error is None:
                resolved_answer = result.output
                break
    else:
        resolved_answer = final_answer

    answer_present = 1.0 if bool(resolved_answer.strip()) else 0.0
    is_incomplete = _looks_incomplete_or_abstention(resolved_answer)
    answer_completeness = 0.0 if answer_present == 0.0 else (0.25 if is_incomplete else 1.0)

    generate_results = [
        r for r in plan_results
        if step_by_id.get(r.step_id) is not None and step_by_id[r.step_id].type == "generate"
    ]
    retrieve_results = [
        r for r in plan_results
        if step_by_id.get(r.step_id) is not None and step_by_id[r.step_id].type == "retrieve"
    ]
    tool_results = [
        r for r in plan_results
        if step_by_id.get(r.step_id) is not None and step_by_id[r.step_id].type == "tool"
    ]
    verify_results = [
        r for r in plan_results
        if step_by_id.get(r.step_id) is not None and step_by_id[r.step_id].type == "verify"
    ]

    core_results = [
        r for r in plan_results
        if step_by_id.get(r.step_id) is None or step_by_id[r.step_id].type != "verify"
    ]
    core_errors = [r.error for r in core_results if r.error is not None]
    any_generate_ok = (
        any(r.error is None for r in generate_results)
        if generate_results
        else answer_present == 1.0
    )
    execution_ok = 1.0 if (not core_errors and any_generate_ok) else 0.0

    # Retrieval evidence inspection.
    passages: list[dict[str, Any]] = []
    retrieve_planned = any(s.type == "retrieve" for s in plan.steps)
    retrieve_failed = any(r.error is not None for r in retrieve_results)
    for res in retrieve_results:
        if res.error is None:
            passages.extend(_parse_passages(res.output))

    retrieval_used = 1.0 if passages else 0.0
    if passages:
        top_sim = max(float(p.get("score", 0.0)) for p in passages)
        retrieval_similarity = max(0.0, min(1.0, top_sim))
        answer_tokens = _tokenize_content(resolved_answer)
        passage_tokens = _tokenize_content(
            " ".join(f"{p.get('title', '')} {p.get('text', '')}" for p in passages)
        )
        retrieval_overlap = (
            len(answer_tokens & passage_tokens) / len(answer_tokens)
            if answer_tokens
            else 0.0
        )
    else:
        retrieval_similarity = 0.0
        retrieval_overlap = 0.0

    # Tool evidence inspection.
    tool_planned = bool(tool_results) or any(s.type == "tool" for s in plan.steps)
    tool_ok_outputs = [r.output for r in tool_results if r.error is None and r.output.strip()]
    tool_failed = any(r.error is not None for r in tool_results)
    tool_used = 1.0 if tool_planned else 0.0
    tool_ok = 1.0 if (tool_planned and tool_ok_outputs and not tool_failed) else 0.0
    tool_grounded = (
        1.0
        if (tool_ok == 1.0 and answer_present == 1.0 and _tool_value_grounded(resolved_answer, tool_ok_outputs))
        else 0.0
    )

    evidence_available = 1.0 if (retrieval_used == 1.0 or tool_ok == 1.0) else 0.0

    signals: dict[str, float] = {
        "answer_present": answer_present,
        "answer_completeness": round(answer_completeness, 4),
        "execution_ok": execution_ok,
        "evidence_available": evidence_available,
        "retrieval_used": retrieval_used,
        "retrieval_similarity": round(retrieval_similarity, 4),
        "retrieval_overlap": round(retrieval_overlap, 4),
        "tool_used": tool_used,
        "tool_ok": tool_ok,
        "tool_number_grounded": tool_grounded,
    }

    # Resolve verification info (explicit param or verify step result in plan).
    active_vr = verification
    verify_failed = False
    if active_vr is None and verify_results:
        last_verify = verify_results[-1]
        active_vr = _parse_verify_step(last_verify)
        if last_verify.error is not None:
            verify_failed = True
    elif active_vr is not None and active_vr.error is not None:
        verify_failed = True

    reasons: list[str] = []

    if answer_present == 0.0:
        score = 0.0
        if tool_failed:
            reasons.append("Calculator tool step failed; no answer was generated.")
        elif core_errors:
            reasons.append(f"Execution failed ({core_errors[0]}); answer is empty.")
        else:
            reasons.append("Generated answer is empty.")
        contradicted = False
    elif tool_used == 1.0 and tool_ok == 0.0:
        score = min(FAILED_EXECUTION_CAP, TOOL_FAILURE_CAP)
        reasons.append("Tool step failed; answer lacks deterministic calculation support.")
        contradicted = False
    elif execution_ok == 0.0:
        score = FAILED_EXECUTION_CAP
        reasons.append(f"Execution encountered error(s): {core_errors[0] if core_errors else 'step failure'}.")
        contradicted = False
    else:
        if tool_ok == 1.0:
            raw_score = (
                TOOL_WEIGHTS["execution_ok"] * execution_ok
                + TOOL_WEIGHTS["answer_completeness"] * answer_completeness
                + TOOL_WEIGHTS["tool_ok"] * tool_ok
                + TOOL_WEIGHTS["tool_number_grounded"] * tool_grounded
            )
            if tool_grounded == 1.0:
                base_score = min(UNVERIFIED_TOOL_CAP, raw_score)
                reasons.append("Answer matches deterministic calculator tool output.")
            else:
                base_score = min(UNGROUNDED_TOOL_CAP, raw_score)
                reasons.append("Calculator ran, but computed value was not matched in answer.")
        elif retrieval_used == 1.0:
            raw_score = (
                RETRIEVAL_WEIGHTS["execution_ok"] * execution_ok
                + RETRIEVAL_WEIGHTS["answer_completeness"] * answer_completeness
                + RETRIEVAL_WEIGHTS["retrieval_similarity"] * retrieval_similarity
                + RETRIEVAL_WEIGHTS["retrieval_overlap"] * retrieval_overlap
            )
            if is_incomplete:
                base_score = min(ABSTENTION_CAP, raw_score)
                reasons.append("Answer expresses abstention or insufficient context.")
            else:
                base_score = min(UNVERIFIED_RETRIEVAL_CAP, raw_score)
                reasons.append(
                    f"Retrieved evidence used (top_sim={retrieval_similarity:.2f}, overlap={retrieval_overlap:.2f})."
                )
        else:
            raw_score = (
                NO_EVIDENCE_WEIGHTS["execution_ok"] * execution_ok
                + NO_EVIDENCE_WEIGHTS["answer_completeness"] * answer_completeness
            )
            if features is not None and features.predicted_tier == "high_risk":
                raw_score -= HIGH_RISK_NO_EVIDENCE_PENALTY
                reasons.append("High-risk query without external retrieval or tool evidence.")
            elif retrieve_planned or retrieve_failed:
                raw_score = min(raw_score, MISSING_RETRIEVAL_CAP)
                reasons.append("Retrieval step produced no passages or failed; answer is ungrounded.")
            else:
                reasons.append("No external retrieval or tool evidence; unverified LLM output.")
            base_score = min(NO_EVIDENCE_CAP, max(0.0, raw_score))

        score, contradicted = _apply_verifier_adjustment(
            base_score, active_vr, verify_failed, signals, reasons
        )

    score = round(max(0.0, min(1.0, score)), 4)

    decision, threshold, effective_tier = evaluate_threshold_decision(
        score,
        plan,
        features=features,
        contradicted=contradicted,
        executed_step_ids=set(results_by_step.keys()),
    )

    reasons.append(
        f"Score {score:.2f} vs threshold {threshold:.2f} ({effective_tier}) -> {decision}."
    )

    return ConfidenceReport(
        score=score,
        signals=signals,
        decision=decision,
        reason=" ".join(reasons),
    )
