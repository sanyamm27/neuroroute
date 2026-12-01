"""Gateway service orchestrating query intake, routing, execution, and telemetry."""

import inspect
import json
import time
from typing import Any, Callable, Optional

from app.config import Settings, settings
from app.estimator.features import estimate_timed
from app.executor.runner import run_plan
from app.retrieval.service import retrieve as default_retrieve
from app.router.fixed import FIXED_PIPELINES, build_fixed_plan
from app.router.rules import build_adaptive_plan, build_probe_plan, needs_probe
from app.schemas import Plan, Query, RetrievalResult, StepResult, Trace
from app.telemetry.store import save_trace

AVAILABLE_PIPELINES: tuple[str, ...] = tuple(FIXED_PIPELINES.keys()) + (
    "neuroroute_rules",
)


class _PerRequestRetriever:
    """Per-request memoizing wrapper so a probe retrieval is reused without double latency.

    Never shared across requests, keeping multi-pipeline benchmark runs fair.
    """

    def __init__(
        self,
        base_retriever: Callable[..., RetrievalResult],
        cfg: Settings,
    ) -> None:
        self._base_retriever = base_retriever
        self._cfg = cfg
        self._has_cfg_param = "cfg" in inspect.signature(base_retriever).parameters
        self._memo: dict[tuple[str, int], RetrievalResult] = {}

    def __call__(
        self,
        query_text: str,
        top_k: int = 3,
        cfg: Optional[Settings] = None,
    ) -> RetrievalResult:
        key = (query_text, int(top_k))
        if key in self._memo:
            return self._memo[key].model_copy(update={"latency_ms": 0.0})

        active_cfg = cfg if cfg is not None else self._cfg
        if self._has_cfg_param:
            result = self._base_retriever(query_text, top_k=top_k, cfg=active_cfg)
        else:
            result = self._base_retriever(query_text, top_k)
        self._memo[key] = result
        return result


def _extract_final_answer(plan: Plan, step_results: list[StepResult]) -> str:
    """Return output of the last successful generate step in plan, or empty string."""
    step_types = {step.step_id: step.type for step in plan.steps}
    for result in reversed(step_results):
        if (
            result.plan_id == plan.plan_id
            and step_types.get(result.step_id) == "generate"
            and result.error is None
        ):
            return result.output
    return ""


def _parse_probe_score(probe_results: list[StepResult]) -> Optional[float]:
    """Extract top-1 similarity score from a probe retrieve StepResult, or None on error."""
    if not probe_results:
        return None
    probe_result = probe_results[0]
    if probe_result.error is not None or not probe_result.output:
        return None
    passages = json.loads(probe_result.output)
    if not passages:
        return 0.0
    return float(passages[0]["score"])


def _handle_neuroroute_rules(
    query: Query,
    cfg: Settings,
    retriever: Optional[Callable[..., Any]],
) -> Trace:
    """Run estimator, optional retrieval probe, rules router, execution, and trace save."""
    features, est_ms = estimate_timed(
        query.text, has_image=query.image_ref is not None
    )
    request_retriever = _PerRequestRetriever(
        retriever if retriever is not None else default_retrieve, cfg
    )

    t_router_0 = time.perf_counter()
    do_probe = needs_probe(features)
    probe_plan = (
        build_probe_plan(query, top_k=cfg.retrieval_top_k) if do_probe else None
    )
    router_ms = (time.perf_counter() - t_router_0) * 1000.0

    plans: list[Plan] = []
    all_results: list[StepResult] = []
    probe_score: Optional[float] = None

    if probe_plan is not None:
        plans.append(probe_plan)
        probe_results = run_plan(
            probe_plan, query, cfg=cfg, retriever=request_retriever
        )
        all_results.extend(probe_results)
        probe_score = _parse_probe_score(probe_results)

        t_final_0 = time.perf_counter()
        final_plan = build_adaptive_plan(
            query,
            features,
            probe_score=probe_score,
            version=2,
            retrieval_top_k=cfg.retrieval_top_k,
        )
        router_ms += (time.perf_counter() - t_final_0) * 1000.0
    else:
        t_final_0 = time.perf_counter()
        final_plan = build_adaptive_plan(
            query,
            features,
            probe_score=None,
            version=1,
            retrieval_top_k=cfg.retrieval_top_k,
        )
        router_ms += (time.perf_counter() - t_final_0) * 1000.0

    plans.append(final_plan)
    final_results = run_plan(
        final_plan, query, cfg=cfg, retriever=request_retriever
    )
    all_results.extend(final_results)

    trace = Trace(
        pipeline_name="neuroroute_rules",
        query=query,
        features=features,
        plans=plans,
        step_results=all_results,
        confidence_reports=[],
        final_answer=_extract_final_answer(final_plan, final_results),
        final_confidence=None,
        routing_overhead_ms=est_ms + router_ms,
    )
    trace.recompute_totals()
    save_trace(trace, db_path=cfg.db_path)
    return trace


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

    if pipeline_name == "neuroroute_rules":
        return _handle_neuroroute_rules(query, active, retriever)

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
