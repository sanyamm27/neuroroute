"""Budget-aware, bounded escalation controller extending existing NeuroRoute plans."""

import json
from typing import Any, Callable, Literal, Optional
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from app.confidence.checker import _looks_incomplete_or_abstention, assess_confidence
from app.config import Settings, settings
from app.escalation.constants import (
    COMPONENT_TO_ROLE,
    CONSERVATIVE_PLACEHOLDER_COST_PER_1M,
    DEFAULT_MAX_ESCALATIONS,
    LOCAL_LOOPBACK_HOSTS,
    MIN_STEP_COST_RESERVE,
    MIN_STEP_LATENCY_RESERVE_MS,
    MIN_STEP_TOKEN_RESERVE,
    MISSING_TELEMETRY_TOKEN_RESERVE,
    MODEL_UPGRADE_ORDER,
)
from app.llm.pricing import is_placeholder_pricing
from app.schemas import Budget, ConfidenceReport, Features, Plan, Query, Step, StepResult


class BudgetCheck(BaseModel):
    """Remaining budget accounting computed strictly from recorded usage."""

    allowed: bool
    budget_present: bool
    tokens_used: int = Field(..., ge=0)
    latency_used_ms: float = Field(..., ge=0.0)
    cost_used: float = Field(..., ge=0.0)
    remaining_tokens: Optional[int] = None
    remaining_latency_ms: Optional[float] = None
    remaining_cost: Optional[float] = None
    required_tokens: int = Field(..., ge=0)
    required_latency_ms: float = Field(..., ge=0.0)
    required_cost: float = Field(..., ge=0.0)
    cost_available: bool
    telemetry_incomplete: bool = False
    reason: str


class EscalationDecision(BaseModel):
    """Explainable decision describing whether and how to escalate an execution plan."""

    should_escalate: bool
    action: Literal[
        "none",
        "verify_only",
        "upgrade_model",
        "add_retrieval_and_upgrade",
        "context_free_fallback",
        "stop_budget_exhausted",
        "stop_max_escalations",
        "stop_no_upgrade",
        "stop_no_evidence_to_verify",
    ]
    strategy: str
    reason: str
    target_component: Optional[str] = None
    include_retrieval: bool = False
    include_verify: bool = False
    budget_check: BudgetCheck
    next_plan: Optional[Plan] = None


class EscalationOutcome(BaseModel):
    """Bounded escalation execution summary preserving all plans, steps, and confidence."""

    plans: list[Plan]
    step_results: list[StepResult]
    confidence_reports: list[ConfidenceReport]
    final_answer: str
    final_confidence: Optional[float] = None
    escalations_performed: int = 0
    decisions: list[EscalationDecision] = Field(default_factory=list)


def _step_reserves(steps: list[Step]) -> tuple[int, float, float]:
    """Compute conservative minimum token, latency, and cost headroom needed for steps."""
    req_tokens = sum(MIN_STEP_TOKEN_RESERVE.get(s.type, 16) for s in steps)
    req_latency = sum(MIN_STEP_LATENCY_RESERVE_MS.get(s.type, 10.0) for s in steps)
    req_cost = sum(MIN_STEP_COST_RESERVE.get(s.type, 0.0001) for s in steps)
    return req_tokens, req_latency, req_cost


def check_budget_for_steps(
    budget: Optional[Budget],
    executed_results: list[StepResult],
    candidate_steps: list[Step],
    *,
    routing_overhead_ms: float = 0.0,
    cost_available: Optional[bool] = None,
    strict_cost_budget: bool = False,
) -> BudgetCheck:
    """Assess whether remaining budget supports candidate_steps without overrunning."""
    req_tokens, req_latency, req_cost = _step_reserves(candidate_steps)
    real_cost_available = (
        not is_placeholder_pricing() if cost_available is None else bool(cost_available)
    )

    tokens_used = sum(r.input_tokens + r.output_tokens for r in executed_results)
    latency_used_ms = sum(r.latency_ms for r in executed_results) + max(0.0, routing_overhead_ms)
    cost_used = sum(r.cost for r in executed_results)

    # Detect error steps whose token/cost telemetry is 0; never assume free usage.
    incomplete_steps = sum(
        1
        for r in executed_results
        if r.error is not None and (r.input_tokens + r.output_tokens) == 0
    )
    telemetry_incomplete = incomplete_steps > 0 or not real_cost_available
    effective_tokens = tokens_used + incomplete_steps * MISSING_TELEMETRY_TOKEN_RESERVE

    if budget is None:
        return BudgetCheck(
            allowed=False,
            budget_present=False,
            tokens_used=tokens_used,
            latency_used_ms=latency_used_ms,
            cost_used=cost_used,
            remaining_tokens=None,
            remaining_latency_ms=None,
            remaining_cost=None,
            required_tokens=req_tokens,
            required_latency_ms=req_latency,
            required_cost=req_cost,
            cost_available=real_cost_available,
            telemetry_incomplete=True,
            reason="Budget is unavailable; refusing escalation instead of assuming unlimited budget.",
        )

    remaining_tokens = max(0, budget.max_tokens - effective_tokens)
    remaining_latency_ms = max(0.0, float(budget.max_latency_ms) - latency_used_ms)

    # When pricing.json holds placeholder zeros, charge a conservative fallback solely for
    # headroom checks when actual cost is 0.0, without fabricating Trace.total_cost.
    effective_cost = cost_used
    if not real_cost_available and cost_used == 0.0:
        effective_cost = (effective_tokens / 1_000_000) * CONSERVATIVE_PLACEHOLDER_COST_PER_1M
    remaining_cost = max(0.0, float(budget.max_cost) - effective_cost)

    if budget.max_cost <= 0.0 or remaining_cost < req_cost:
        return BudgetCheck(
            allowed=False,
            budget_present=True,
            tokens_used=tokens_used,
            latency_used_ms=latency_used_ms,
            cost_used=cost_used,
            remaining_tokens=remaining_tokens,
            remaining_latency_ms=remaining_latency_ms,
            remaining_cost=remaining_cost,
            required_tokens=req_tokens,
            required_latency_ms=req_latency,
            required_cost=req_cost,
            cost_available=real_cost_available,
            telemetry_incomplete=telemetry_incomplete,
            reason=(
                f"Insufficient cost budget: remaining={remaining_cost:.6f} < "
                f"required={req_cost:.6f}."
            ),
        )

    if strict_cost_budget and not real_cost_available:
        return BudgetCheck(
            allowed=False,
            budget_present=True,
            tokens_used=tokens_used,
            latency_used_ms=latency_used_ms,
            cost_used=cost_used,
            remaining_tokens=remaining_tokens,
            remaining_latency_ms=remaining_latency_ms,
            remaining_cost=remaining_cost,
            required_tokens=req_tokens,
            required_latency_ms=req_latency,
            required_cost=req_cost,
            cost_available=False,
            telemetry_incomplete=True,
            reason="Cost pricing is unavailable (placeholder rates) under strict cost budget; escalation refused.",
        )

    if remaining_tokens < req_tokens:
        return BudgetCheck(
            allowed=False,
            budget_present=True,
            tokens_used=tokens_used,
            latency_used_ms=latency_used_ms,
            cost_used=cost_used,
            remaining_tokens=remaining_tokens,
            remaining_latency_ms=remaining_latency_ms,
            remaining_cost=remaining_cost,
            required_tokens=req_tokens,
            required_latency_ms=req_latency,
            required_cost=req_cost,
            cost_available=real_cost_available,
            telemetry_incomplete=telemetry_incomplete,
            reason=(
                f"Insufficient token budget: remaining={remaining_tokens} < "
                f"required={req_tokens}."
            ),
        )

    if remaining_latency_ms < req_latency:
        return BudgetCheck(
            allowed=False,
            budget_present=True,
            tokens_used=tokens_used,
            latency_used_ms=latency_used_ms,
            cost_used=cost_used,
            remaining_tokens=remaining_tokens,
            remaining_latency_ms=remaining_latency_ms,
            remaining_cost=remaining_cost,
            required_tokens=req_tokens,
            required_latency_ms=req_latency,
            required_cost=req_cost,
            cost_available=real_cost_available,
            telemetry_incomplete=telemetry_incomplete,
            reason=(
                f"Insufficient latency budget: remaining={remaining_latency_ms:.2f}ms < "
                f"required={req_latency:.2f}ms."
            ),
        )

    cost_note = (
        " (placeholder pricing active; conservative floor checked)"
        if not real_cost_available
        else ""
    )
    return BudgetCheck(
        allowed=True,
        budget_present=True,
        tokens_used=tokens_used,
        latency_used_ms=latency_used_ms,
        cost_used=cost_used,
        remaining_tokens=remaining_tokens,
        remaining_latency_ms=remaining_latency_ms,
        remaining_cost=remaining_cost,
        required_tokens=req_tokens,
        required_latency_ms=req_latency,
        required_cost=req_cost,
        cost_available=real_cost_available,
        telemetry_incomplete=telemetry_incomplete,
        reason=(
            f"Budget allows escalation: rem_tokens={remaining_tokens}, "
            f"rem_latency_ms={remaining_latency_ms:.2f}, rem_cost={remaining_cost:.6f}{cost_note}."
        ),
    )


def _extract_plan_context(
    plan: Plan, step_results: list[StepResult]
) -> tuple[str, Optional[str], bool, bool, bool, list[dict[str, Any]], list[str]]:
    """Inspect plan + results for last model, answer, retrieval/tool state, and verify flag."""
    step_by_id = {s.step_id: s for s in plan.steps}
    plan_results = [r for r in step_results if r.plan_id == plan.plan_id]

    last_gen_component: Optional[str] = None
    answer = ""
    had_retrieval = False
    had_tool = False
    has_verify = False
    passages: list[dict[str, Any]] = []
    tool_results: list[str] = []

    for step in plan.steps:
        if step.type == "generate":
            last_gen_component = step.component
        elif step.type == "retrieve":
            had_retrieval = True
        elif step.type == "tool":
            had_tool = True
        elif step.type == "verify":
            has_verify = True

    for res in plan_results:
        step = step_by_id.get(res.step_id)
        if step is None or res.error is not None:
            continue
        if step.type == "generate":
            answer = res.output
        elif step.type == "retrieve" and res.output.strip():
            try:
                loaded = json.loads(res.output)
                if isinstance(loaded, list):
                    passages.extend(p for p in loaded if isinstance(p, dict))
            except json.JSONDecodeError:
                pass
        elif step.type == "tool" and res.output.strip():
            tool_results.append(res.output)

    return (
        answer,
        last_gen_component,
        had_retrieval,
        had_tool,
        has_verify,
        passages,
        tool_results,
    )


def resolve_model_identity(
    component_or_role: str,
    cfg: Optional[Settings] = None,
) -> tuple[str, Optional[int], str]:
    """Return a normalized (host, port, model_name) tuple for capability comparison.

    In mock mode (LLM_MOCK=true), each role receives a unique identity so offline
    tests simulating multi-tier models continue to exercise full escalation.
    """
    key = component_or_role.strip().lower()
    role = COMPONENT_TO_ROLE.get(key)
    if role is None:
        raise ValueError(f"Unsupported LLM component or role: {component_or_role!r}")

    active_cfg = cfg if cfg is not None else settings
    if active_cfg.llm_mock:
        return ("mock", 0, f"mock-{role}")

    role_map = {
        "small": (active_cfg.llm_small_base_url, active_cfg.llm_small_model),
        "medium": (active_cfg.llm_medium_base_url, active_cfg.llm_medium_model),
        "large": (active_cfg.llm_large_base_url, active_cfg.llm_large_model),
        "verifier": (active_cfg.llm_verifier_base_url, active_cfg.llm_verifier_model),
    }
    raw_url, raw_model = role_map[role]
    cleaned_url = raw_url.strip().rstrip("/").lower()
    model_name = raw_model.strip().rstrip("/").lower()

    host = ""
    port: Optional[int] = None
    if cleaned_url:
        parsed = urlsplit(cleaned_url if "://" in cleaned_url else f"http://{cleaned_url}")
        host = (parsed.hostname or "").strip().lower()
        if host in LOCAL_LOOPBACK_HOSTS:
            host = "localhost"
        if parsed.port is not None:
            port = parsed.port
        elif parsed.scheme == "http":
            port = 80
        elif parsed.scheme == "https":
            port = 443

    if not host and not model_name:
        return ("", None, f"unconfigured-{role}")
    return (host, port, model_name)


def _next_stronger_component(current: Optional[str]) -> Optional[str]:
    """Return the next stronger model in MODEL_UPGRADE_ORDER, or None at top tier."""
    if current is None:
        return "medium_llm"
    if current not in MODEL_UPGRADE_ORDER:
        return None
    idx = MODEL_UPGRADE_ORDER.index(current)
    if idx + 1 >= len(MODEL_UPGRADE_ORDER):
        return None
    return MODEL_UPGRADE_ORDER[idx + 1]


def _select_next_upgrade_component(
    current: Optional[str],
    *,
    is_high_risk: bool,
    had_retrieval: bool,
    tried: set[tuple[Optional[str], bool, bool]],
    cfg: Optional[Settings] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Select the next stronger component whose underlying model differs from current."""
    if current is None:
        candidates = ["large_llm"] if is_high_risk else ["medium_llm", "large_llm"]
        current_identity = None
    elif current not in MODEL_UPGRADE_ORDER:
        return None, None
    else:
        idx = MODEL_UPGRADE_ORDER.index(current)
        candidates = list(MODEL_UPGRADE_ORDER[idx + 1 :])
        if is_high_risk:
            candidates = [c for c in candidates if c != "medium_llm"]
        current_identity = (
            resolve_model_identity(current, cfg)
            if current in COMPONENT_TO_ROLE
            else None
        )

    skipped_same_model: list[str] = []
    for candidate in candidates:
        if (candidate, had_retrieval, True) in tried:
            continue
        if current_identity is not None and candidate in COMPONENT_TO_ROLE:
            if resolve_model_identity(candidate, cfg) == current_identity:
                skipped_same_model.append(candidate)
                continue
        return candidate, None

    if skipped_same_model and current_identity is not None:
        host, port, model_name = current_identity
        endpoint = f"{host}:{port}" if port is not None else host
        skipped_list = ", ".join(skipped_same_model)
        return (
            None,
            (
                f"Skipped upgrade ({skipped_list}): roles share the same underlying model "
                f"({model_name or 'unknown'} at {endpoint or 'default'}); re-asking it cannot improve capability."
            ),
        )
    return None, None


def _build_verify_only_plan(
    query: Query,
    prev_plan: Plan,
    answer: str,
    passages: list[dict[str, Any]],
    tool_results: list[str],
    route_reason: str,
) -> Plan:
    """Build a standalone verification plan reusing prior plan output and evidence."""
    return Plan(
        query_id=query.query_id,
        steps=[
            Step(
                step_id="esc-verify-1",
                type="verify",
                component="verifier_llm",
                depends_on=[],
                params={
                    "answer": answer,
                    "passages": passages,
                    "tool_results": tool_results,
                    "allow_without_evidence": True,
                },
            )
        ],
        budget=prev_plan.budget,
        version=prev_plan.version + 1,
        router_name="escalation",
        route_reason=route_reason,
    )


def _build_context_free_fallback_plan(
    query: Query,
    prev_plan: Plan,
    component: str,
    route_reason: str,
) -> Plan:
    """Build a single-step context-free generate plan retrying without retrieval."""
    return Plan(
        query_id=query.query_id,
        steps=[
            Step(
                step_id="esc-generate-1",
                type="generate",
                component=component,
                depends_on=[],
                params={},
            )
        ],
        budget=prev_plan.budget,
        version=prev_plan.version + 1,
        router_name="escalation",
        route_reason=route_reason,
    )


def _build_upgrade_plan(
    query: Query,
    prev_plan: Plan,
    target_component: str,
    *,
    include_retrieval: bool,
    include_tool: bool,
    retrieval_top_k: int,
    include_verify: bool,
    route_reason: str,
    grounding: Optional[str] = None,
) -> Plan:
    """Build a bounded upgraded DAG reusing existing step types and components."""
    steps: list[Step] = []
    gen_deps: list[str] = []

    if include_tool:
        tool_id = "esc-tool-1"
        steps.append(
            Step(
                step_id=tool_id,
                type="tool",
                component="calculator",
                depends_on=[],
            )
        )
        gen_deps.append(tool_id)

    if include_retrieval:
        ret_id = "esc-retrieve-1"
        steps.append(
            Step(
                step_id=ret_id,
                type="retrieve",
                component="retriever",
                depends_on=[],
                params={"top_k": retrieval_top_k},
            )
        )
        gen_deps.append(ret_id)

    resolved_grounding = grounding
    if resolved_grounding is None and include_retrieval:
        # NeuroRoute adaptive plans use soft grounding after retrieval; other callers default to strict.
        if prev_plan.router_name in {"rules", "rules_probe", "escalation"}:
            resolved_grounding = "soft"
        else:
            resolved_grounding = next(
                (
                    str(s.params.get("grounding", "strict"))
                    for s in prev_plan.steps
                    if s.type == "generate"
                ),
                "strict",
            )

    gen_params: dict[str, Any] = {}
    if include_retrieval and resolved_grounding is not None:
        gen_params["grounding"] = resolved_grounding

    gen_id = "esc-generate-1"
    steps.append(
        Step(
            step_id=gen_id,
            type="generate",
            component=target_component,
            depends_on=gen_deps,
            params=gen_params,
        )
    )

    if include_verify:
        steps.append(
            Step(
                step_id="esc-verify-1",
                type="verify",
                component="verifier_llm",
                depends_on=[gen_id],
                params={"allow_without_evidence": True},
            )
        )

    return Plan(
        query_id=query.query_id,
        steps=steps,
        budget=prev_plan.budget,
        version=prev_plan.version + 1,
        router_name="escalation",
        route_reason=route_reason,
    )


def decide_escalation(
    query: Query,
    current_plan: Plan,
    all_step_results: list[StepResult],
    confidence_report: Optional[ConfidenceReport],
    *,
    features: Optional[Features] = None,
    escalation_count: int = 0,
    max_escalations: int = DEFAULT_MAX_ESCALATIONS,
    tried_signatures: Optional[set[tuple[Optional[str], bool, bool]]] = None,
    routing_overhead_ms: float = 0.0,
    cost_available: Optional[bool] = None,
    strict_cost_budget: bool = False,
    retrieval_top_k: int = 3,
    cfg: Optional[Settings] = None,
) -> EscalationDecision:
    """Determine whether and how to escalate within budget and max-escalation limits."""
    active_report = (
        confidence_report
        if confidence_report is not None
        else assess_confidence(query, current_plan, all_step_results, features=features)
    )
    tried = set(tried_signatures or set())
    (
        answer,
        last_component,
        had_retrieval,
        had_tool,
        already_verified,
        passages,
        tool_results,
    ) = _extract_plan_context(current_plan, all_step_results)

    is_high_risk = features is not None and features.predicted_tier == "high_risk"
    needs_escalation = (
        active_report.decision in {"escalate", "stop_low_confidence"}
        or active_report.signals.get("execution_ok", 1.0) == 0.0
    )

    # Check Strategy (Fix 3): Context-free fallback when retrieval yielded an abstention.
    # Must respect max_escalations, budgets, and loop guard (run at most once per trace).
    is_abstention = bool(answer.strip()) and _looks_incomplete_or_abstention(answer)
    fallback_already_tried = (
        "context_free_fallback" in (current_plan.route_reason or "").lower()
        or any(
            ret and comp == last_component and not ver
            for comp, ret, ver in tried
        )
        and not had_retrieval
    )
    if (
        had_retrieval
        and is_abstention
        and last_component is not None
        and (last_component, False, False) not in tried
        and not fallback_already_tried
    ):
        if escalation_count >= max_escalations:
            zero_budget = check_budget_for_steps(
                current_plan.budget,
                all_step_results,
                [],
                routing_overhead_ms=routing_overhead_ms,
                cost_available=cost_available,
                strict_cost_budget=strict_cost_budget,
            )
            return EscalationDecision(
                should_escalate=False,
                action="stop_max_escalations",
                strategy="context_free_fallback",
                reason=f"Maximum escalation limit reached ({escalation_count}/{max_escalations}) before context-free fallback.",
                budget_check=zero_budget,
            )

        fb_reason = f"context_free_fallback: retry {last_component} without retrieval after abstention"
        fb_plan = _build_context_free_fallback_plan(
            query, current_plan, last_component, fb_reason
        )
        fb_budget = check_budget_for_steps(
            current_plan.budget,
            all_step_results,
            fb_plan.steps,
            routing_overhead_ms=routing_overhead_ms,
            cost_available=cost_available,
            strict_cost_budget=strict_cost_budget,
        )
        if not fb_budget.allowed:
            return EscalationDecision(
                should_escalate=False,
                action="stop_budget_exhausted",
                strategy="context_free_fallback",
                reason=f"Context-free fallback blocked by budget constraints: {fb_budget.reason}",
                target_component=last_component,
                include_retrieval=False,
                include_verify=False,
                budget_check=fb_budget,
            )
        return EscalationDecision(
            should_escalate=True,
            action="context_free_fallback",
            strategy="context_free_fallback",
            reason=fb_reason,
            target_component=last_component,
            include_retrieval=False,
            include_verify=False,
            budget_check=fb_budget,
            next_plan=fb_plan,
        )

    # Check Strategy: High-risk query not yet verified (avoid duplicate verification).
    if is_high_risk and not already_verified and answer.strip():
        has_evidence = bool(passages) or bool(tool_results)
        if not has_evidence:
            zero_budget = check_budget_for_steps(
                current_plan.budget,
                all_step_results,
                [],
                routing_overhead_ms=routing_overhead_ms,
                cost_available=cost_available,
                strict_cost_budget=strict_cost_budget,
            )
            return EscalationDecision(
                should_escalate=False,
                action="stop_no_evidence_to_verify",
                strategy="high_risk_verify",
                reason=(
                    "stop_no_evidence_to_verify: high-risk path has no retrieval passages "
                    "or tool output to verify."
                ),
                budget_check=zero_budget,
            )

        if escalation_count >= max_escalations:
            zero_budget = check_budget_for_steps(
                current_plan.budget,
                all_step_results,
                [],
                routing_overhead_ms=routing_overhead_ms,
                cost_available=cost_available,
                strict_cost_budget=strict_cost_budget,
            )
            return EscalationDecision(
                should_escalate=False,
                action="stop_max_escalations",
                strategy="high_risk_verify",
                reason=f"Maximum escalation count ({max_escalations}) reached before high-risk verification.",
                budget_check=zero_budget,
            )

        verify_reason = "high_risk_verify: trigger verification on high-risk path"
        verify_plan = _build_verify_only_plan(
            query, current_plan, answer, passages, tool_results, verify_reason
        )
        budget_check = check_budget_for_steps(
            current_plan.budget,
            all_step_results,
            verify_plan.steps,
            routing_overhead_ms=routing_overhead_ms,
            cost_available=cost_available,
            strict_cost_budget=strict_cost_budget,
        )
        if not budget_check.allowed:
            return EscalationDecision(
                should_escalate=False,
                action="stop_budget_exhausted",
                strategy="high_risk_verify",
                reason=f"High-risk verification blocked by budget: {budget_check.reason}",
                budget_check=budget_check,
            )

        sig = (last_component, had_retrieval, True)
        if sig in tried:
            return EscalationDecision(
                should_escalate=False,
                action="stop_no_upgrade",
                strategy="high_risk_verify",
                reason="Verification already attempted for current configuration; skipping duplicate check.",
                budget_check=budget_check,
            )

        return EscalationDecision(
            should_escalate=True,
            action="verify_only",
            strategy="high_risk_verify",
            reason=verify_reason,
            target_component="verifier_llm",
            include_retrieval=False,
            include_verify=True,
            budget_check=budget_check,
            next_plan=verify_plan,
        )

    # High-confidence (and verified if high-risk) answers do not escalate unnecessarily.
    if not needs_escalation:
        check = check_budget_for_steps(
            current_plan.budget,
            all_step_results,
            [],
            routing_overhead_ms=routing_overhead_ms,
            cost_available=cost_available,
            strict_cost_budget=strict_cost_budget,
        )
        return EscalationDecision(
            should_escalate=False,
            action="none",
            strategy="sufficient_confidence",
            reason=f"Confidence sufficient ({active_report.score:.2f}); no escalation needed.",
            budget_check=check,
        )

    # Bounded escalation limit guard.
    if escalation_count >= max_escalations:
        check = check_budget_for_steps(
            current_plan.budget,
            all_step_results,
            [],
            routing_overhead_ms=routing_overhead_ms,
            cost_available=cost_available,
            strict_cost_budget=strict_cost_budget,
        )
        return EscalationDecision(
            should_escalate=False,
            action="stop_max_escalations",
            strategy="max_escalations_guard",
            reason=f"Maximum escalation limit reached ({escalation_count}/{max_escalations}).",
            budget_check=check,
        )

    # Choose next upgrade target from existing components with genuinely different capability.
    next_component, same_model_reason = _select_next_upgrade_component(
        last_component,
        is_high_risk=is_high_risk,
        had_retrieval=had_retrieval,
        tried=tried,
        cfg=cfg,
    )

    if next_component is not None:
        strategy = (
            "failed_or_insufficient_verification"
            if already_verified
            else "low_confidence_model_upgrade"
        )
        reason = (
            f"{strategy}: upgrading {last_component or 'initial'} -> {next_component} + verify "
            f"(confidence={active_report.score:.2f})."
        )
        upgrade_plan = _build_upgrade_plan(
            query,
            current_plan,
            next_component,
            include_retrieval=had_retrieval,
            include_tool=had_tool,
            retrieval_top_k=retrieval_top_k,
            include_verify=True,
            route_reason=reason,
        )
        action: Literal["upgrade_model", "add_retrieval_and_upgrade"] = "upgrade_model"
        inc_ret = had_retrieval
    elif not already_verified and answer.strip() and same_model_reason is None:
        # Already at large_llm, but never verified yet -> verify once (no duplicate loop).
        sig = (last_component, had_retrieval, True)
        if sig in tried:
            check = check_budget_for_steps(
                current_plan.budget,
                all_step_results,
                [],
                routing_overhead_ms=routing_overhead_ms,
                cost_available=cost_available,
                strict_cost_budget=strict_cost_budget,
            )
            return EscalationDecision(
                should_escalate=False,
                action="stop_no_upgrade",
                strategy="no_further_upgrade",
                reason="Already verified at highest model tier; no further escalation available.",
                budget_check=check,
            )
        strategy = "verify_unverified_large"
        reason = (
            f"{strategy}: verifying existing {last_component} answer "
            f"(confidence={active_report.score:.2f})."
        )
        upgrade_plan = _build_verify_only_plan(
            query, current_plan, answer, passages, tool_results, reason
        )
        action = "verify_only"
        next_component = "verifier_llm"
        inc_ret = False
    elif (
        not had_retrieval
        and not had_tool
        and features is not None
        and features.needs_retrieval
        and not any(r.step_id == "probe-1" for r in all_step_results)
        and "probe miss" not in (current_plan.route_reason or "").lower()
        and "context_free_fallback" not in (current_plan.route_reason or "").lower()
        and not any(ret for _, ret, _ in tried)
        and (last_component, True, True) not in tried
    ):
        target = last_component or "large_llm"
        strategy = "add_missing_retrieval"
        reason = f"{strategy}: adding retrieval + verify with {target}."
        upgrade_plan = _build_upgrade_plan(
            query,
            current_plan,
            target,
            include_retrieval=True,
            include_tool=False,
            retrieval_top_k=retrieval_top_k,
            include_verify=True,
            route_reason=reason,
        )
        action = "add_retrieval_and_upgrade"
        next_component = target
        inc_ret = True
    else:
        check = check_budget_for_steps(
            current_plan.budget,
            all_step_results,
            [],
            routing_overhead_ms=routing_overhead_ms,
            cost_available=cost_available,
            strict_cost_budget=strict_cost_budget,
        )
        return EscalationDecision(
            should_escalate=False,
            action="stop_no_upgrade",
            strategy="no_further_upgrade",
            reason=same_model_reason
            or "No stronger model, new evidence source, or unverified step remains.",
            budget_check=check,
        )

    budget_check = check_budget_for_steps(
        current_plan.budget,
        all_step_results,
        upgrade_plan.steps,
        routing_overhead_ms=routing_overhead_ms,
        cost_available=cost_available,
        strict_cost_budget=strict_cost_budget,
    )
    if not budget_check.allowed:
        return EscalationDecision(
            should_escalate=False,
            action="stop_budget_exhausted",
            strategy=strategy,
            reason=f"Escalation blocked by budget constraints: {budget_check.reason}",
            target_component=next_component,
            include_retrieval=inc_ret,
            include_verify=True,
            budget_check=budget_check,
        )

    return EscalationDecision(
        should_escalate=True,
        action=action,
        strategy=strategy,
        reason=reason,
        target_component=next_component,
        include_retrieval=inc_ret,
        include_verify=True,
        budget_check=budget_check,
        next_plan=upgrade_plan,
    )


def run_escalation_loop(
    query: Query,
    initial_plan: Plan,
    initial_results: list[StepResult],
    initial_confidence: Optional[ConfidenceReport],
    *,
    execute_plan_fn: Callable[..., list[StepResult]],
    features: Optional[Features] = None,
    cfg: Optional[Settings] = None,
    retriever: Optional[Callable[..., Any]] = None,
    routing_overhead_ms: float = 0.0,
    cost_available: Optional[bool] = None,
    prior_results: Optional[list[StepResult]] = None,
) -> EscalationOutcome:
    """Execute bounded budget-aware escalation rounds while preserving best answer and history."""
    active_cfg = cfg if cfg is not None else settings
    max_escalations = (
        max(0, active_cfg.max_escalations) if active_cfg.escalation_enabled else 0
    )

    plans: list[Plan] = [initial_plan]
    all_results: list[StepResult] = list(prior_results or []) + list(initial_results)

    resolved_initial_conf = (
        initial_confidence
        if initial_confidence is not None
        else assess_confidence(query, initial_plan, initial_results, features=features)
    )
    confidence_reports: list[ConfidenceReport] = [resolved_initial_conf]

    init_ans, init_comp, init_ret, _, init_ver, _, _ = _extract_plan_context(
        initial_plan, initial_results
    )
    best_answer = init_ans
    best_confidence = resolved_initial_conf
    latest_plan = initial_plan
    latest_results = list(initial_results)
    latest_confidence = resolved_initial_conf

    tried_signatures: set[tuple[Optional[str], bool, bool]] = {
        (init_comp, init_ret, init_ver)
    }
    decisions: list[EscalationDecision] = []
    escalations_performed = 0

    for _ in range(max_escalations + 1):
        decision = decide_escalation(
            query=query,
            current_plan=latest_plan,
            all_step_results=all_results,
            confidence_report=latest_confidence,
            features=features,
            escalation_count=escalations_performed,
            max_escalations=max_escalations,
            tried_signatures=tried_signatures,
            routing_overhead_ms=routing_overhead_ms,
            cost_available=cost_available,
            strict_cost_budget=active_cfg.strict_cost_budget,
            retrieval_top_k=active_cfg.retrieval_top_k,
            cfg=active_cfg,
        )
        decisions.append(decision)

        if not decision.should_escalate or decision.next_plan is None:
            if decision.action in {
                "stop_budget_exhausted",
                "stop_max_escalations",
                "stop_no_upgrade",
                "stop_no_evidence_to_verify",
            } and (escalations_performed > 0 or latest_confidence.decision == "escalate"):
                updated_reason = f"{latest_confidence.reason} Escalation stopped: {decision.reason}"
                confidence_reports[-1] = latest_confidence.model_copy(
                    update={"decision": "stop_low_confidence", "reason": updated_reason}
                )
                best_confidence = confidence_reports[-1]
            break

        next_plan = decision.next_plan
        plans.append(next_plan)
        escalations_performed += 1

        next_results = execute_plan_fn(
            next_plan, query, cfg=active_cfg, retriever=retriever
        )
        all_results.extend(next_results)

        if decision.action == "verify_only":
            verify_res = next(
                (r for r in reversed(next_results) if r.plan_id == next_plan.plan_id),
                None,
            )
            # Re-score the previous answer & evidence incorporating the new verify result.
            synthetic_plan = latest_plan.model_copy(
                update={"steps": list(latest_plan.steps) + list(next_plan.steps)}
            )
            synthetic_results = list(latest_results) + (
                [verify_res.model_copy(update={"plan_id": latest_plan.plan_id})]
                if verify_res is not None
                else []
            )
            new_conf = assess_confidence(
                query,
                synthetic_plan,
                synthetic_results,
                final_answer=best_answer,
                features=features,
            )
            confidence_reports.append(new_conf)
            best_confidence = new_conf
            latest_confidence = new_conf
            latest_plan = synthetic_plan
            latest_results = synthetic_results
            _, cur_comp, cur_ret, _, _, _, _ = _extract_plan_context(
                latest_plan, latest_results
            )
            tried_signatures.add((cur_comp, cur_ret, True))
        else:
            cand_ans, cand_comp, cand_ret, _, cand_ver, _, _ = _extract_plan_context(
                next_plan, next_results
            )
            tried_signatures.add((cand_comp, cand_ret, cand_ver))
            new_conf = assess_confidence(
                query,
                next_plan,
                next_results,
                final_answer=cand_ans,
                features=features,
            )
            # Never silently discard a previously valid answer if escalation failed or regressed.
            gen_ok = any(
                r.error is None
                for r in next_results
                if any(s.step_id == r.step_id and s.type == "generate" for s in next_plan.steps)
            )
            non_abstention_fallback = (
                decision.action == "context_free_fallback"
                and cand_ans.strip()
                and gen_ok
                and not _looks_incomplete_or_abstention(cand_ans)
            )
            if non_abstention_fallback or (
                cand_ans.strip()
                and gen_ok
                and (not best_answer.strip() or new_conf.score >= best_confidence.score)
            ):
                best_answer = cand_ans
                best_confidence = new_conf
            elif best_answer.strip() and (not gen_ok or not cand_ans.strip()):
                new_conf = new_conf.model_copy(
                    update={
                        "score": best_confidence.score,
                        "reason": (
                            f"{new_conf.reason} Preserved previous valid answer after escalation generation failure."
                        ),
                    }
                )
            confidence_reports.append(new_conf)
            latest_plan = next_plan
            latest_results = next_results
            latest_confidence = new_conf

    return EscalationOutcome(
        plans=plans,
        step_results=all_results,
        confidence_reports=confidence_reports,
        final_answer=best_answer,
        final_confidence=best_confidence.score if best_confidence is not None else None,
        escalations_performed=escalations_performed,
        decisions=decisions,
    )
