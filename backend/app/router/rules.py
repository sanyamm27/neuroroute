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
    """Return True when a retrieval similarity probe should check document grounding."""
    return (
        features.predicted_tier != "high_risk"
        and not features.needs_tool
        and not features.needs_retrieval
    )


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

    # Rule 2: High-risk query -> strong model (plus retrieval when needed).
    # A verify step will be added here in a later task.
    elif features.predicted_tier == "high_risk":
        if features.needs_retrieval:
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
                ),
            ]
            route_reason = "high_risk with retrieval: retriever + large_llm"
        else:
            steps = [
                Step(
                    step_id="step-1",
                    type="generate",
                    component="large_llm",
                    depends_on=[],
                )
            ]
            route_reason = "high_risk: large_llm"

    # Rule 3: Document-grounded via estimator flag or probe similarity hit.
    elif features.needs_retrieval or (
        probe_score is not None and probe_score >= PROBE_SCORE_THRESHOLD
    ):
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
            ),
        ]
        if features.needs_retrieval:
            route_reason = f"needs_retrieval: retriever + {gen_component}"
        else:
            route_reason = (
                f"probe hit ({probe_score:.4f} >= {PROBE_SCORE_THRESHOLD}): "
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
            route_reason = f"probe failed; general fallback: {gen_component}"
        elif needs_probe(features):
            route_reason = (
                f"probe miss ({probe_score:.4f} < {PROBE_SCORE_THRESHOLD}): "
                f"{gen_component}"
            )
        else:
            route_reason = f"general ({features.predicted_tier}): {gen_component}"

    return Plan(
        query_id=query.query_id,
        steps=steps,
        budget=budget,
        version=version,
        router_name="rules",
        route_reason=route_reason,
    )
