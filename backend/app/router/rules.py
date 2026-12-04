"""Pure rules-based adaptive plan generator (no I/O or model calls)."""

from typing import Optional

from app.config import settings
from app.router.constants import (
    DIFFICULTY_LARGE,
    DIFFICULTY_MEDIUM,
    PROBE_SCORE_THRESHOLD,
    TIER_BUDGETS,
)
from app.schemas import Budget, Features, Plan, Query, Step


def _budget_for_tier(tier: str) -> Budget:
    """Build a Budget from TIER_BUDGETS for the predicted tier."""
    spec = TIER_BUDGETS[tier]
    return Budget(
        max_tokens=int(spec["max_tokens"]),
        max_latency_ms=int(spec["max_latency_ms"]),
        max_cost=float(spec["max_cost"]),
    )


def needs_probe(features: Features) -> bool:
    """Return True for all non-tool queries so probe similarity decides retrieval."""
    return not features.needs_tool


def build_probe_plan(query: Query, top_k: Optional[int] = None) -> Plan:
    """Build a single-step retrieval probe plan (version 1, router_name 'rules_probe')."""
    resolved_top_k = top_k if top_k is not None else settings.retrieval_top_k
    return Plan(
        query_id=query.query_id,
        steps=[
            Step(
                step_id="probe-1",
                type="retrieve",
                component="retriever",
                depends_on=[],
                params={"top_k": resolved_top_k},
            )
        ],
        budget=_budget_for_tier("moderate"),
        version=1,
        router_name="rules_probe",
        route_reason="retrieval probe",
    )


def build_adaptive_plan(
    query: Query,
    features: Features,
    probe_score: Optional[float] = None,
    version: int = 1,
    retrieval_top_k: Optional[int] = None,
) -> Plan:
    """Build a per-query execution DAG from estimated features and optional probe score."""
    top_k = retrieval_top_k if retrieval_top_k is not None else settings.retrieval_top_k
    budget = _budget_for_tier(features.predicted_tier)

    # Rule 1: Calculation request -> calculator tool + small_llm formatter.
    if features.needs_tool:
        steps = [
            Step(
                step_id="step-1",
                type="tool",
                component="calculator",
                depends_on=[],
            ),
            Step(
                step_id="step-2",
                type="generate",
                component="small_llm",
                depends_on=["step-1"],
            ),
        ]
        route_reason = "needs_tool: calculator + small_llm"

    # Rule 2: High-risk query -> strong model (plus retrieval only when probe passes).
    # Keep features.needs_retrieval strictly advisory in route_reason.
    elif features.predicted_tier == "high_risk":
        if probe_score is not None and probe_score >= PROBE_SCORE_THRESHOLD:
            steps = [
                Step(
                    step_id="step-1",
                    type="retrieve",
                    component="retriever",
                    depends_on=[],
                    params={"top_k": top_k},
                ),
                Step(
                    step_id="step-2",
                    type="generate",
                    component="large_llm",
                    depends_on=["step-1"],
                    params={"grounding": "soft"},
                ),
            ]
            route_reason = (
                f"high_risk with retrieval (probe {probe_score:.4f} >= {PROBE_SCORE_THRESHOLD}, "
                f"advisory_needs_retrieval={features.needs_retrieval}): retriever + large_llm"
            )
        else:
            steps = [
                Step(
                    step_id="step-1",
                    type="generate",
                    component="large_llm",
                    depends_on=[],
                )
            ]
            if probe_score is None:
                route_reason = (
                    f"high_risk (probe unavailable, advisory_needs_retrieval={features.needs_retrieval}): "
                    f"large_llm"
                )
            else:
                route_reason = (
                    f"high_risk (probe {probe_score:.4f} < {PROBE_SCORE_THRESHOLD}, "
                    f"advisory_needs_retrieval={features.needs_retrieval}): large_llm"
                )

    # Rule 3: Document-grounded only when probe similarity meets PROBE_SCORE_THRESHOLD.
    elif probe_score is not None and probe_score >= PROBE_SCORE_THRESHOLD:
        gen_component = (
            "large_llm"
            if features.difficulty_score >= DIFFICULTY_LARGE
            else "medium_llm"
        )
        steps = [
            Step(
                step_id="step-1",
                type="retrieve",
                component="retriever",
                depends_on=[],
                params={"top_k": top_k},
            ),
            Step(
                step_id="step-2",
                type="generate",
                component=gen_component,
                depends_on=["step-1"],
                params={"grounding": "soft"},
            ),
        ]
        route_reason = (
            f"probe hit ({probe_score:.4f} >= {PROBE_SCORE_THRESHOLD}, "
            f"advisory_needs_retrieval={features.needs_retrieval}): "
            f"retriever + {gen_component}"
        )

    # Rule 4: General query with no retrieval/tool; route by difficulty score.
    else:
        if features.difficulty_score >= DIFFICULTY_LARGE:
            gen_component = "large_llm"
        elif features.difficulty_score >= DIFFICULTY_MEDIUM:
            gen_component = "medium_llm"
        else:
            gen_component = "small_llm"

        steps = [
            Step(
                step_id="step-1",
                type="generate",
                component=gen_component,
                depends_on=[],
            )
        ]
        if needs_probe(features) and probe_score is None:
            route_reason = (
                f"probe failed (advisory_needs_retrieval={features.needs_retrieval}); "
                f"general fallback: {gen_component}"
            )
        elif needs_probe(features):
            route_reason = (
                f"probe miss ({probe_score:.4f} < {PROBE_SCORE_THRESHOLD}, "
                f"advisory_needs_retrieval={features.needs_retrieval}): {gen_component}"
            )
        else:
            route_reason = (
                f"general ({features.predicted_tier}, "
                f"advisory_needs_retrieval={features.needs_retrieval}): {gen_component}"
            )

    return Plan(
        query_id=query.query_id,
        steps=steps,
        budget=budget,
        version=version,
        router_name="rules",
        route_reason=route_reason,
    )
