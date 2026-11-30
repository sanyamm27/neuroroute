"""Tests for Pydantic v2 data contracts in app.schemas."""

from datetime import timezone

import pytest
from pydantic import ValidationError

from app.schemas import (
    Budget,
    ConfidenceReport,
    Features,
    Plan,
    Query,
    Step,
    StepResult,
    Trace,
)


def _sample_features() -> Features:
    return Features(
        length_chars=24,
        length_words=5,
        has_numbers=True,
        has_math_operators=True,
        risk_score=0.1,
        difficulty_score=0.3,
        needs_retrieval=False,
        needs_tool=True,
        needs_vision=False,
        predicted_tier="moderate",
    )


def _sample_plan(query_id: str) -> Plan:
    return Plan(
        query_id=query_id,
        steps=[
            Step(
                step_id="step-1",
                type="tool",
                component="calculator",
                depends_on=[],
                params={"expression": "2 + 2"},
            ),
            Step(
                step_id="step-2",
                type="generate",
                component="small_llm",
                depends_on=["step-1"],
            ),
        ],
        budget=Budget(max_tokens=512, max_latency_ms=1500, max_cost=0.05),
        router_name="rules",
    )


def test_valid_objects_construct() -> None:
    """All schema models construct cleanly with valid inputs and defaults."""
    query = Query(text="What is 2 + 2?")
    assert query.query_id
    assert query.created_at.tzinfo == timezone.utc

    features = _sample_features()
    plan = _sample_plan(query.query_id)
    assert plan.version == 1
    assert plan.steps[1].params == {}

    step_result = StepResult(
        step_id="step-1",
        plan_id=plan.plan_id,
        output="4",
        latency_ms=12.5,
        input_tokens=10,
        output_tokens=2,
        cost=0.0001,
    )
    confidence = ConfidenceReport(
        score=0.92,
        signals={"tool_success": 1.0, "model_self_rating": 0.85},
        decision="return",
        reason="Tool succeeded with high confidence.",
    )
    trace = Trace(
        pipeline_name="neuroroute_rules",
        query=query,
        features=features,
        plans=[plan],
        step_results=[step_result],
        confidence_reports=[confidence],
        final_answer="4",
        final_confidence=0.92,
    )

    assert trace.correct is None
    assert trace.query.query_id == query.query_id


def test_invalid_values_are_rejected() -> None:
    """Validation errors are raised for out-of-range or malformed fields."""
    with pytest.raises(ValidationError):
        Query(text="")

    with pytest.raises(ValidationError):
        Query(text="   ")

    with pytest.raises(ValidationError):
        ConfidenceReport(
            score=1.5,
            signals={},
            decision="return",
            reason="Out of range score.",
        )

    with pytest.raises(ValidationError):
        StepResult(
            step_id="step-1",
            plan_id="plan-1",
            output="x",
            latency_ms=10.0,
            input_tokens=5,
            output_tokens=5,
            cost=-0.01,
        )

    with pytest.raises(ValidationError):
        Budget(max_tokens=100, max_latency_ms=500, max_cost=-1.0)

    with pytest.raises(ValidationError):
        Features(
            length_chars=10,
            length_words=2,
            has_numbers=False,
            has_math_operators=False,
            risk_score=0.2,
            difficulty_score=0.2,
            needs_retrieval=False,
            needs_tool=False,
            needs_vision=False,
            predicted_tier="unknown_tier",  # type: ignore[arg-type]
        )


def test_recompute_totals_sums_step_results() -> None:
    """Trace.recompute_totals sums cost and latency_ms across all step_results."""
    query = Query(text="Explain photosynthesis briefly.")
    plan = _sample_plan(query.query_id)
    results = [
        StepResult(
            step_id="step-1",
            plan_id=plan.plan_id,
            output="ok",
            latency_ms=15.5,
            input_tokens=10,
            output_tokens=5,
            cost=0.002,
        ),
        StepResult(
            step_id="step-2",
            plan_id=plan.plan_id,
            output="Photosynthesis converts light into chemical energy.",
            latency_ms=120.25,
            input_tokens=30,
            output_tokens=12,
            cost=0.008,
        ),
    ]
    trace = Trace(
        pipeline_name="neuroroute_rules",
        query=query,
        plans=[plan],
        step_results=results,
        final_answer=results[1].output,
    )

    trace.recompute_totals()
    assert trace.total_cost == pytest.approx(0.010)
    assert trace.total_latency_ms == pytest.approx(135.75)
