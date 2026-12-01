"""FastAPI entrypoint for the NeuroRoute adaptive inference backend."""

from contextlib import asynccontextmanager
from datetime import datetime
import json
import logging
from typing import Optional

from fastapi import FastAPI, HTTPException, Query as QueryParam
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from app.config import settings
from app.estimator.features import estimate_timed
from app.gateway.service import AVAILABLE_PIPELINES, handle_query
from app.retrieval.service import retrieve
from app.schemas import Features, Trace
from app.telemetry.db import init_db
from app.telemetry.store import get_trace, list_traces

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite telemetry tables and optionally warm up retrieval."""
    init_db(settings.db_path)
    if settings.warmup_retriever:
        # Warm up the corpus and embedding model once at startup so cold-start
        # loading time is excluded from per-query latency measurements.
        try:
            retrieve("warmup", top_k=1, cfg=settings)
        except Exception as exc:
            logger.warning("Retriever warm-up skipped: %s", exc)
    yield


app = FastAPI(
    title="NeuroRoute",
    description="Adaptive AI inference architecture API.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    """HTTP request payload for POST /query."""

    text: str
    pipeline: str = "always_small"
    image_ref: Optional[str] = None

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        """Reject empty or whitespace-only query strings with HTTP 422."""
        if not value.strip():
            raise ValueError("Query text must not be empty.")
        return value


class StepSummary(BaseModel):
    """Compact per-step execution summary returned by POST /query."""

    step_id: str
    component: str
    latency_ms: float
    cost: float
    error: Optional[str] = None


class RetrievedItem(BaseModel):
    """Compact retrieved passage metadata returned by POST /query."""

    passage_id: str
    title: str
    score: float


class QueryResponse(BaseModel):
    """HTTP response payload for POST /query."""

    query_id: str
    pipeline_name: str
    answer: str
    total_cost: float
    total_latency_ms: float
    input_tokens: int
    output_tokens: int
    error: Optional[str] = None
    steps: list[StepSummary]
    retrieved: list[RetrievedItem] = Field(default_factory=list)
    features: Optional[Features] = None
    route_reason: Optional[str] = None
    plan_versions: int = 1
    routing_overhead_ms: float = 0.0
    probe_score: Optional[float] = None


class TraceSummary(BaseModel):
    """Compact trace summary returned by GET /traces."""

    query_id: str
    pipeline_name: str
    query_text: str
    predicted_tier: Optional[str] = None
    final_answer: str
    final_confidence: Optional[float] = None
    total_cost: float
    total_latency_ms: float
    correct: Optional[bool] = None
    created_at: datetime


class EstimateRequest(BaseModel):
    """HTTP request payload for POST /estimate."""

    text: str
    has_image: bool = False

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        """Reject empty or whitespace-only query strings with HTTP 422."""
        if not value.strip():
            raise ValueError("Query text must not be empty.")
        return value


class EstimateResponse(BaseModel):
    """HTTP response payload for POST /estimate."""

    features: Features
    latency_ms: float


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status."""
    _ = settings.app_env
    return {"status": "ok"}


@app.get("/pipelines", response_model=list[str])
def get_pipelines() -> list[str]:
    """Return all available baseline and adaptive pipeline names."""
    return list(AVAILABLE_PIPELINES)


@app.post("/estimate", response_model=EstimateResponse)
def run_estimate(payload: EstimateRequest) -> EstimateResponse:
    """Compute heuristic complexity features and timing without calling LLMs."""
    features, latency_ms = estimate_timed(payload.text, has_image=payload.has_image)
    return EstimateResponse(features=features, latency_ms=latency_ms)


@app.post("/query", response_model=QueryResponse)
def run_query(payload: QueryRequest) -> QueryResponse:
    """Execute a query through the requested pipeline and return the summarized Trace."""
    try:
        trace = handle_query(
            text=payload.text,
            pipeline_name=payload.pipeline,
            image_ref=payload.image_ref,
            cfg=settings,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    component_by_step = {
        (plan.plan_id, step.step_id): step.component
        for plan in trace.plans
        for step in plan.steps
    }
    first_error = next(
        (result.error for result in trace.step_results if result.error is not None),
        None,
    )
    final_plan = trace.plans[-1] if trace.plans else None
    retrieved_items: list[RetrievedItem] = []
    if final_plan is not None:
        final_types = {step.step_id: step.type for step in final_plan.steps}
        for result in trace.step_results:
            if (
                result.plan_id == final_plan.plan_id
                and final_types.get(result.step_id) == "retrieve"
                and result.error is None
                and result.output
            ):
                for item in json.loads(result.output):
                    retrieved_items.append(
                        RetrievedItem(
                            passage_id=item["passage_id"],
                            title=item["title"],
                            score=float(item["score"]),
                        )
                    )

    probe_score: Optional[float] = None
    if len(trace.plans) >= 2 and trace.plans[0].router_name == "rules_probe":
        probe_plan = trace.plans[0]
        for result in trace.step_results:
            if (
                result.plan_id == probe_plan.plan_id
                and result.error is None
                and result.output
            ):
                probe_passages = json.loads(result.output)
                probe_score = float(probe_passages[0]["score"]) if probe_passages else 0.0
                break

    return QueryResponse(
        query_id=trace.query.query_id,
        pipeline_name=trace.pipeline_name,
        answer=trace.final_answer,
        total_cost=trace.total_cost,
        total_latency_ms=trace.total_latency_ms,
        input_tokens=sum(result.input_tokens for result in trace.step_results),
        output_tokens=sum(result.output_tokens for result in trace.step_results),
        error=first_error,
        steps=[
            StepSummary(
                step_id=result.step_id,
                component=component_by_step.get(
                    (result.plan_id, result.step_id), "unknown"
                ),
                latency_ms=result.latency_ms,
                cost=result.cost,
                error=result.error,
            )
            for result in trace.step_results
        ],
        retrieved=retrieved_items,
        features=trace.features,
        route_reason=final_plan.route_reason if final_plan is not None else None,
        plan_versions=len(trace.plans),
        routing_overhead_ms=trace.routing_overhead_ms,
        probe_score=probe_score,
    )


@app.get("/traces", response_model=list[TraceSummary])
def get_traces(
    pipeline_name: Optional[str] = None,
    limit: int = QueryParam(default=100, ge=1, le=1000),
) -> list[TraceSummary]:
    """List stored trace summaries, optionally filtered by pipeline_name."""
    effective_pipeline = (
        pipeline_name.strip() or None if pipeline_name is not None else None
    )
    traces = list_traces(
        pipeline_name=effective_pipeline,
        limit=limit,
        db_path=settings.db_path,
    )
    return [
        TraceSummary(
            query_id=trace.query.query_id,
            pipeline_name=trace.pipeline_name,
            query_text=trace.query.text,
            predicted_tier=(
                trace.features.predicted_tier if trace.features is not None else None
            ),
            final_answer=trace.final_answer,
            final_confidence=trace.final_confidence,
            total_cost=trace.total_cost,
            total_latency_ms=trace.total_latency_ms,
            correct=trace.correct,
            created_at=trace.created_at,
        )
        for trace in traces
    ]


@app.get("/traces/{query_id}", response_model=Trace)
def get_trace_detail(
    query_id: str,
    pipeline_name: Optional[str] = None,
) -> Trace:
    """Return the full stored Trace JSON for a query_id, or 404 if missing."""
    effective_pipeline = (
        pipeline_name.strip() or None if pipeline_name is not None else None
    )
    trace = get_trace(
        query_id=query_id,
        pipeline_name=effective_pipeline,
        db_path=settings.db_path,
    )
    if trace is None:
        raise HTTPException(
            status_code=404,
            detail=f"Trace not found for query_id={query_id!r}.",
        )
    return trace
