"""Plan executor running DAG steps and recording per-step telemetry."""

import inspect
import json
import time
from typing import Any, Callable, Optional

from app.config import Settings, settings
from app.executor.prompts import build_grounded_prompt
from app.llm.factory import get_client
from app.retrieval.service import retrieve as default_retrieve
from app.schemas import Plan, Query, Step, StepResult
from app.tools.calculator import evaluate as evaluate_expression
from app.tools.calculator import extract_expression

DEFAULT_MAX_TOKENS = 512
DEFAULT_TEMPERATURE = 0.0

# Single source of truth mapping execution component names to LLM client roles.
COMPONENT_ROLE_MAP: dict[str, str] = {
    "small_llm": "small",
    "medium_llm": "medium",
    "large_llm": "large",
    "verifier_llm": "verifier",
}


def _zero_error_result(step_id: str, plan_id: str, error: str) -> StepResult:
    """Create a failed StepResult with zero latency, tokens, and cost."""
    return StepResult(
        step_id=step_id,
        plan_id=plan_id,
        output="",
        latency_ms=0.0,
        input_tokens=0,
        output_tokens=0,
        cost=0.0,
        error=error,
    )


def _topological_order(steps: list[Step]) -> tuple[list[Step], list[Step]]:
    """Return (executable_steps_in_order, unresolved_cyclic_steps) without raising."""
    remaining = list(steps)
    completed_ids: set[str] = set()
    ordered: list[Step] = []

    while remaining:
        progressed = False
        next_remaining: list[Step] = []
        for step in remaining:
            if all(dep in completed_ids for dep in step.depends_on):
                ordered.append(step)
                completed_ids.add(step.step_id)
                progressed = True
            else:
                next_remaining.append(step)
        if not progressed:
            return ordered, next_remaining
        remaining = next_remaining

    return ordered, []


def _call_retriever(
    retriever: Callable[..., Any],
    query_text: str,
    top_k: int,
    cfg: Settings,
) -> Any:
    """Invoke either the default retrieve(..., cfg=...) or an injected test callable."""
    params = inspect.signature(retriever).parameters
    if "cfg" in params:
        return retriever(query_text, top_k=top_k, cfg=cfg)
    return retriever(query_text, top_k)


def _run_retrieve_step(
    step: Step,
    plan_id: str,
    query: Query,
    cfg: Settings,
    retriever: Callable[..., Any],
) -> StepResult:
    """Execute a dense retrieval step and serialize passages as JSON."""
    top_k = int(step.params.get("top_k", cfg.retrieval_top_k))
    try:
        result = _call_retriever(retriever, query.text, top_k, cfg)
    except Exception as exc:
        return _zero_error_result(step.step_id, plan_id, str(exc))

    passages_payload = [passage.model_dump() for passage in result.passages]
    # Retrieval cost is zero because embeddings run locally; latency is still counted.
    return StepResult(
        step_id=step.step_id,
        plan_id=plan_id,
        output=json.dumps(passages_payload, ensure_ascii=False),
        latency_ms=result.latency_ms,
        input_tokens=0,
        output_tokens=0,
        cost=0.0,
        error=None,
    )


def _run_tool_step(
    step: Step,
    plan_id: str,
    query: Query,
) -> StepResult:
    """Execute a deterministic tool step (currently only 'calculator')."""
    if step.component != "calculator":
        return _zero_error_result(
            step.step_id,
            plan_id,
            f"Unknown tool component: {step.component!r}",
        )

    raw_expression = step.params.get("expression")
    expression = (
        str(raw_expression).strip()
        if raw_expression is not None and str(raw_expression).strip()
        else extract_expression(query.text)
    )
    if not expression:
        return _zero_error_result(step.step_id, plan_id, "no expression found")

    start = time.perf_counter()
    calc_result = evaluate_expression(expression)
    latency_ms = (time.perf_counter() - start) * 1000.0

    if calc_result.error is not None:
        return StepResult(
            step_id=step.step_id,
            plan_id=plan_id,
            output="",
            latency_ms=latency_ms,
            input_tokens=0,
            output_tokens=0,
            cost=0.0,
            error=calc_result.error,
        )

    return StepResult(
        step_id=step.step_id,
        plan_id=plan_id,
        output=f"{calc_result.expression} = {calc_result.formatted}",
        latency_ms=latency_ms,
        input_tokens=0,
        output_tokens=0,
        cost=0.0,
        error=None,
    )


def _resolve_generate_inputs(
    step: Step,
    query: Query,
    step_by_id: dict[str, Step],
    results_by_id: dict[str, StepResult],
) -> tuple[str, str]:
    """Select prompt and system message from upstream retrieve and tool dependencies."""
    passages: Optional[list[dict[str, Any]]] = None
    tool_results: list[str] = []

    for dep_id in step.depends_on:
        dep_step = step_by_id.get(dep_id)
        dep_result = results_by_id.get(dep_id)
        if dep_step is None or dep_result is None or dep_result.error is not None:
            continue

        if dep_step.type == "retrieve":
            loaded = json.loads(dep_result.output) if dep_result.output else []
            if passages is None:
                passages = []
            passages.extend(loaded)
        elif dep_step.type == "tool" and dep_result.output:
            tool_results.append(dep_result.output)

    default_system, prompt = build_grounded_prompt(
        query.text,
        passages=passages,
        tool_results=tool_results or None,
    )
    system_prompt = str(step.params.get("system", default_system))
    return prompt, system_prompt


def _run_generate_step(
    step: Step,
    plan_id: str,
    query: Query,
    cfg: Settings,
    step_by_id: dict[str, Step],
    results_by_id: dict[str, StepResult],
) -> StepResult:
    """Execute a single generate step via the configured LLM client."""
    role = COMPONENT_ROLE_MAP.get(step.component)
    if role is None:
        return _zero_error_result(
            step.step_id, plan_id, f"Unknown LLM component: {step.component!r}"
        )

    try:
        client = get_client(role, cfg=cfg)
    except ValueError as exc:
        return _zero_error_result(step.step_id, plan_id, str(exc))

    prompt, system_prompt = _resolve_generate_inputs(
        step, query, step_by_id, results_by_id
    )
    max_tokens = int(step.params.get("max_tokens", DEFAULT_MAX_TOKENS))
    temperature = float(step.params.get("temperature", DEFAULT_TEMPERATURE))

    response = client.generate(
        prompt=prompt,
        system=system_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
    )

    return StepResult(
        step_id=step.step_id,
        plan_id=plan_id,
        output="" if response.error else response.text,
        latency_ms=response.latency_ms,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        cost=response.cost,
        error=response.error,
    )


def run_plan(
    plan: Plan,
    query: Query,
    cfg: Optional[Settings] = None,
    retriever: Optional[Callable[..., Any]] = None,
) -> list[StepResult]:
    """Execute plan steps in dependency order and return a StepResult per step."""
    active_cfg = cfg if cfg is not None else settings
    active_retriever = retriever if retriever is not None else default_retrieve

    ordered_steps, unresolved_steps = _topological_order(plan.steps)
    step_by_id = {step.step_id: step for step in plan.steps}
    results_by_id: dict[str, StepResult] = {}
    results: list[StepResult] = []

    for step in ordered_steps:
        failed_dep = next(
            (
                dep_id
                for dep_id in step.depends_on
                if dep_id not in results_by_id or results_by_id[dep_id].error is not None
            ),
            None,
        )
        if failed_dep is not None:
            step_result = _zero_error_result(
                step.step_id, plan.plan_id, f"dependency {failed_dep} failed"
            )
        elif step.type == "generate":
            step_result = _run_generate_step(
                step, plan.plan_id, query, active_cfg, step_by_id, results_by_id
            )
        elif step.type == "retrieve":
            step_result = _run_retrieve_step(
                step, plan.plan_id, query, active_cfg, active_retriever
            )
        elif step.type == "tool":
            step_result = _run_tool_step(step, plan.plan_id, query)
        else:
            step_result = _zero_error_result(
                step.step_id, plan.plan_id, "step type not implemented yet"
            )

        results_by_id[step.step_id] = step_result
        results.append(step_result)

    for step in unresolved_steps:
        step_result = _zero_error_result(
            step.step_id,
            plan.plan_id,
            f"dependency {step.depends_on[0]} failed"
            if step.depends_on
            else "cyclic dependency in plan",
        )
        results_by_id[step.step_id] = step_result
        results.append(step_result)

    return results
