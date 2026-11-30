"""Tests for SQLite telemetry initialization and trace persistence."""

from pathlib import Path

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
from app.telemetry.db import get_connection, init_db
from app.telemetry.store import get_trace, list_traces, save_trace


def _build_trace(
    query: Query,
    pipeline_name: str,
    final_answer: str = "42",
    correct: bool | None = None,
) -> Trace:
    plan = Plan(
        query_id=query.query_id,
        steps=[
            Step(
                step_id="s1",
                type="generate",
                component="small_llm",
                depends_on=[],
                params={"temperature": 0.0},
            )
        ],
        budget=Budget(max_tokens=256, max_latency_ms=1000, max_cost=0.02),
        router_name=pipeline_name,
    )
    step_result = StepResult(
        step_id="s1",
        plan_id=plan.plan_id,
        output=final_answer,
        latency_ms=85.0,
        input_tokens=14,
        output_tokens=6,
        cost=0.0005,
    )
    trace = Trace(
        pipeline_name=pipeline_name,
        query=query,
        features=Features(
            length_chars=len(query.text),
            length_words=len(query.text.split()),
            has_numbers=False,
            has_math_operators=False,
            risk_score=0.05,
            difficulty_score=0.1,
            needs_retrieval=False,
            needs_tool=False,
            needs_vision=False,
            predicted_tier="easy",
        ),
        plans=[plan],
        step_results=[step_result],
        confidence_reports=[
            ConfidenceReport(
                score=0.95,
                signals={"self_rating": 0.95},
                decision="return",
                reason="High confidence.",
            )
        ],
        final_answer=final_answer,
        final_confidence=0.95,
        correct=correct,
    )
    trace.recompute_totals()
    return trace


def test_trace_round_trip_equality(tmp_path: Path) -> None:
    """Full Trace survives save_trace -> get_trace and equals the original."""
    db_path = tmp_path / "test_telemetry.db"
    init_db(db_path)

    query = Query(text="What is the capital of France?")
    trace = _build_trace(query, pipeline_name="neuroroute_rules", final_answer="Paris", correct=True)

    save_trace(trace, db_path=db_path)
    loaded = get_trace(query.query_id, db_path=db_path)

    assert loaded is not None
    assert loaded == trace


def test_saving_same_key_twice_replaces_row(tmp_path: Path) -> None:
    """Re-saving (query_id, pipeline_name) replaces existing trace and step rows."""
    db_path = tmp_path / "test_telemetry.db"
    init_db(db_path)

    query = Query(text="Summarize Newton's first law.")
    first = _build_trace(query, pipeline_name="neuroroute_rules", final_answer="Draft 1")
    save_trace(first, db_path=db_path)

    updated = _build_trace(query, pipeline_name="neuroroute_rules", final_answer="Updated answer", correct=True)
    save_trace(updated, db_path=db_path)

    conn = get_connection(db_path)
    try:
        trace_count = conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0]
        step_count = conn.execute("SELECT COUNT(*) FROM step_results").fetchone()[0]
    finally:
        conn.close()

    assert trace_count == 1
    assert step_count == 1
    loaded = get_trace(query.query_id, pipeline_name="neuroroute_rules", db_path=db_path)
    assert loaded is not None
    assert loaded.final_answer == "Updated answer"
    assert loaded.correct is True


def test_two_pipelines_same_query_both_stored(tmp_path: Path) -> None:
    """Same query_id can be stored independently under different pipeline_names."""
    db_path = tmp_path / "test_telemetry.db"
    init_db(db_path)

    query = Query(text="Calculate 15% of 240.")
    trace_small = _build_trace(query, pipeline_name="always_small", final_answer="36")
    trace_rules = _build_trace(query, pipeline_name="neuroroute_rules", final_answer="36.0")

    save_trace(trace_small, db_path=db_path)
    save_trace(trace_rules, db_path=db_path)

    loaded_small = get_trace(query.query_id, pipeline_name="always_small", db_path=db_path)
    loaded_rules = get_trace(query.query_id, pipeline_name="neuroroute_rules", db_path=db_path)

    assert loaded_small == trace_small
    assert loaded_rules == trace_rules
    assert len(list_traces(db_path=db_path)) == 2


def test_list_traces_filters_by_pipeline_name(tmp_path: Path) -> None:
    """list_traces returns all or pipeline-filtered traces up to limit."""
    db_path = tmp_path / "test_telemetry.db"
    init_db(db_path)

    q1 = Query(text="Query one")
    q2 = Query(text="Query two")
    save_trace(_build_trace(q1, pipeline_name="always_small"), db_path=db_path)
    save_trace(_build_trace(q1, pipeline_name="neuroroute_rules"), db_path=db_path)
    save_trace(_build_trace(q2, pipeline_name="neuroroute_rules"), db_path=db_path)

    rules_traces = list_traces(pipeline_name="neuroroute_rules", db_path=db_path)
    small_traces = list_traces(pipeline_name="always_small", db_path=db_path)
    all_traces = list_traces(db_path=db_path)

    assert len(rules_traces) == 2
    assert all(t.pipeline_name == "neuroroute_rules" for t in rules_traces)
    assert len(small_traces) == 1
    assert small_traces[0].query.query_id == q1.query_id
    assert len(all_traces) == 3
