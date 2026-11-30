"""Fixed baseline plan builder for comparing adaptive routing against static paths."""

from typing import Any, Optional

from app.config import Settings, settings
from app.schemas import Budget, Plan, Query, Step

# Registry of fixed baseline pipelines; new baselines (e.g. fixed_rag) register here.
FIXED_PIPELINES: dict[str, list[dict[str, Any]]] = {
    "always_small": [
        {
            "step_id": "step-1",
            "type": "generate",
            "component": "small_llm",
            "depends_on": [],
            "params": {},
        }
    ],
    "always_large": [
        {
            "step_id": "step-1",
            "type": "generate",
            "component": "large_llm",
            "depends_on": [],
            "params": {},
        }
    ],
}


def build_fixed_plan(
    pipeline_name: str,
    query: Query,
    cfg: Optional[Settings] = None,
) -> Plan:
    """Build a static execution Plan for a named fixed baseline pipeline."""
    if pipeline_name not in FIXED_PIPELINES:
        available = ", ".join(sorted(FIXED_PIPELINES))
        raise ValueError(
            f"Unknown pipeline {pipeline_name!r}. Available pipelines: {available}."
        )

    active = cfg if cfg is not None else settings
    steps = [Step(**spec) for spec in FIXED_PIPELINES[pipeline_name]]
    budget = Budget(
        max_tokens=active.default_max_tokens,
        max_latency_ms=active.default_max_latency_ms,
        max_cost=active.default_max_cost,
    )

    return Plan(
        query_id=query.query_id,
        steps=steps,
        budget=budget,
        version=1,
        router_name=pipeline_name,
    )
