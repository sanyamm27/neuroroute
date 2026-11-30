"""Fixed baseline plan builder for comparing adaptive routing against static paths."""

from typing import Any, Optional

from app.config import Settings, settings
from app.schemas import Budget, Plan, Query, Step

# Registry of fixed baseline pipelines; new baselines register here.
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
    "fixed_rag": [
        {
            "step_id": "step-1",
            "type": "retrieve",
            "component": "retriever",
            "depends_on": [],
            "params": {"top_k": None},
        },
        {
            "step_id": "step-2",
            "type": "generate",
            "component": "medium_llm",
            "depends_on": ["step-1"],
            "params": {},
        },
    ],
}


def _materialize_step(spec: dict[str, Any], cfg: Settings) -> Step:
    """Copy a step spec and fill runtime defaults such as retrieval top_k."""
    params = dict(spec.get("params", {}))
    if spec["type"] == "retrieve" and params.get("top_k") is None:
        params["top_k"] = cfg.retrieval_top_k
    return Step(
        step_id=spec["step_id"],
        type=spec["type"],
        component=spec["component"],
        depends_on=list(spec.get("depends_on", [])),
        params=params,
    )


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
    steps = [_materialize_step(spec, active) for spec in FIXED_PIPELINES[pipeline_name]]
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
