"""Plan executor running DAG steps and recording per-step telemetry."""

from typing import Optional

from app.config import Settings
from app.llm.factory import get_client
from app.schemas import Plan, Query, Step, StepResult

DEFAULT_SYSTEM_PROMPT = "Answer accurately and concisely."
DEFAULT_MAX_TOKENS = 512
DEFAULT_TEMPERATURE = 0.0

# Single source of truth mapping execution component names to LLM client roles.
COMPONENT_ROLE_MAP: dict[str, str] = {
    "small_llm": "small",
    "medium_llm": "medium",
    "large_llm": "large",
    "verifier_llm": "verifier",
}


def _topological_sort(steps: list[Step]) -> list[Step]:
    """Order steps so every step runs after all steps in its depends_on list."""
    remaining = list(steps)
    completed_ids: set[str] = set()
    ordered: list[Step] = []

    known_ids = {step.step_id for step in steps}
    for step in steps:
        unknown_deps = [dep for dep in step.depends_on if dep not in known_ids]
        if unknown_deps:
            raise ValueError(
                f"Step {step.step_id!r} depends on unknown step(s): {unknown_deps}"
            )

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
            cycle_ids = [step.step_id for step in remaining]
            raise ValueError(f"Cycle detected in plan steps: {cycle_ids}")
        remaining = next_remaining

    return ordered


def _run_generate_step(
    step: Step,
    plan_id: str,
    query: Query,
    cfg: Optional[Settings],
) -> StepResult:
    """Execute a single generate step via the configured LLM client."""
    role = COMPONENT_ROLE_MAP.get(step.component)
    if role is None:
        return StepResult(
            step_id=step.step_id,
            plan_id=plan_id,
            output="",
            latency_ms=0.0,
            input_tokens=0,
            output_tokens=0,
            cost=0.0,
            error=f"Unknown LLM component: {step.component!r}",
        )

    try:
        client = get_client(role, cfg=cfg)
    except ValueError as exc:
        return StepResult(
            step_id=step.step_id,
            plan_id=plan_id,
            output="",
            latency_ms=0.0,
            input_tokens=0,
            output_tokens=0,
            cost=0.0,
            error=str(exc),
        )

    system_prompt = str(step.params.get("system", DEFAULT_SYSTEM_PROMPT))
    max_tokens = int(step.params.get("max_tokens", DEFAULT_MAX_TOKENS))
    temperature = float(step.params.get("temperature", DEFAULT_TEMPERATURE))

    response = client.generate(
        prompt=query.text,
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
) -> list[StepResult]:
    """Execute all steps in topological order and return a StepResult per step."""
    ordered_steps = _topological_sort(plan.steps)
    results: list[StepResult] = []

    for step in ordered_steps:
        if step.type == "generate":
            results.append(_run_generate_step(step, plan.plan_id, query, cfg))
        else:
            results.append(
                StepResult(
                    step_id=step.step_id,
                    plan_id=plan.plan_id,
                    output="",
                    latency_ms=0.0,
                    input_tokens=0,
                    output_tokens=0,
                    cost=0.0,
                    error="step type not implemented yet",
                )
            )

    return results
