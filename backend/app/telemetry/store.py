"""CRUD helpers for saving and querying NeuroRoute execution traces."""

from pathlib import Path
from typing import Optional, Union

from app.schemas import Step, Trace
from app.telemetry.db import get_connection


def _build_step_lookup(trace: Trace) -> tuple[dict[tuple[str, str], Step], dict[str, Step]]:
    """Index planned steps by (plan_id, step_id) and step_id for flat row enrichment."""
    by_plan_and_step: dict[tuple[str, str], Step] = {}
    by_step: dict[str, Step] = {}
    for plan in trace.plans:
        for step in plan.steps:
            by_plan_and_step[(plan.plan_id, step.step_id)] = step
            by_step[step.step_id] = step
    return by_plan_and_step, by_step


def save_trace(trace: Trace, db_path: Optional[Union[str, Path]] = None) -> None:
    """Persist a Trace and its flattened StepResults, replacing any prior entry with the same key."""
    query_id = trace.query.query_id
    pipeline_name = trace.pipeline_name
    predicted_tier = trace.features.predicted_tier if trace.features is not None else None
    correct_int = None if trace.correct is None else int(trace.correct)
    created_at_iso = trace.created_at.isoformat()
    trace_json = trace.model_dump_json()

    by_plan_and_step, by_step = _build_step_lookup(trace)

    conn = get_connection(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO traces (
                    query_id,
                    pipeline_name,
                    predicted_tier,
                    final_confidence,
                    total_cost,
                    total_latency_ms,
                    correct,
                    created_at,
                    trace_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    query_id,
                    pipeline_name,
                    predicted_tier,
                    trace.final_confidence,
                    trace.total_cost,
                    trace.total_latency_ms,
                    correct_int,
                    created_at_iso,
                    trace_json,
                ),
            )

            # Replace flattened step rows for this (query_id, pipeline_name) so re-saves never duplicate.
            conn.execute(
                "DELETE FROM step_results WHERE query_id = ? AND pipeline_name = ?",
                (query_id, pipeline_name),
            )

            step_rows = []
            for result in trace.step_results:
                step = by_plan_and_step.get((result.plan_id, result.step_id)) or by_step.get(
                    result.step_id
                )
                component = step.component if step is not None else "unknown"
                step_type = step.type if step is not None else "unknown"
                step_rows.append(
                    (
                        query_id,
                        pipeline_name,
                        result.step_id,
                        result.plan_id,
                        component,
                        step_type,
                        result.latency_ms,
                        result.input_tokens,
                        result.output_tokens,
                        result.cost,
                        result.error,
                    )
                )

            if step_rows:
                conn.executemany(
                    """
                    INSERT INTO step_results (
                        query_id,
                        pipeline_name,
                        step_id,
                        plan_id,
                        component,
                        type,
                        latency_ms,
                        input_tokens,
                        output_tokens,
                        cost,
                        error
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    step_rows,
                )
    finally:
        conn.close()


def get_trace(
    query_id: str,
    pipeline_name: Optional[str] = None,
    db_path: Optional[Union[str, Path]] = None,
) -> Optional[Trace]:
    """Fetch a single Trace by query_id (and optional pipeline_name), or None if not found."""
    conn = get_connection(db_path)
    try:
        if pipeline_name is not None:
            row = conn.execute(
                """
                SELECT trace_json
                FROM traces
                WHERE query_id = ? AND pipeline_name = ?
                """,
                (query_id, pipeline_name),
            ).fetchone()
        else:
            row = conn.execute(
                """
                SELECT trace_json
                FROM traces
                WHERE query_id = ?
                ORDER BY rowid DESC
                LIMIT 1
                """,
                (query_id,),
            ).fetchone()
    finally:
        conn.close()

    if row is None:
        return None
    return Trace.model_validate_json(row["trace_json"])


def list_traces(
    pipeline_name: Optional[str] = None,
    limit: int = 100,
    db_path: Optional[Union[str, Path]] = None,
) -> list[Trace]:
    """List stored Traces ordered by newest first, optionally filtered by pipeline_name."""
    conn = get_connection(db_path)
    try:
        if pipeline_name is not None:
            rows = conn.execute(
                """
                SELECT trace_json
                FROM traces
                WHERE pipeline_name = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (pipeline_name, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT trace_json
                FROM traces
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
    finally:
        conn.close()

    return [Trace.model_validate_json(row["trace_json"]) for row in rows]
