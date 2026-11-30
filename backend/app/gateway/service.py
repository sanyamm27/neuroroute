"""Gateway service orchestrating query intake, execution, and trace persistence."""

from typing import Any, Callable, Optional

from app.config import Settings, settings
from app.executor.runner import run_plan
from app.router.fixed import build_fixed_plan
from app.schemas import Plan, Query, StepResult, Trace
from app.telemetry.store import save_trace


def _extract_final_answer(plan: Plan, step_results: list[StepResult]) -> str:
    """Return output of the last successful generate step, or empty string on failure."""
    step_types = {step.step_id: step.type for step in plan.steps}
    for result in reversed(step_results):
        if step_types.get(result.step_id) == "generate" and result.error is None:
            return result.output
    return ""


def handle_query(
    text: str,
    pipeline_name: str = "always_small",
    image_ref: Optional[str] = None,
    cfg: Optional[Settings] = None,
    retriever: Optional[Callable[..., Any]] = None,
) -> Trace:
    """Process an incoming query through the requested pipeline and persist its Trace."""
    active = cfg if cfg is not None else settings
    query = Query(text=text, image_ref=image_ref)
    plan = build_fixed_plan(pipeline_name, query, cfg=active)
    step_results = run_plan(plan, query, cfg=active, retriever=retriever)
    final_answer = _extract_final_answer(plan, step_results)

    trace = Trace(
        pipeline_name=pipeline_name,
        query=query,
        features=None,
        plans=[plan],
        step_results=step_results,
        confidence_reports=[],
        final_answer=final_answer,
        final_confidence=None,
    )
    trace.recompute_totals()
    save_trace(trace, db_path=active.db_path)
    return trace
