"""Pydantic v2 data contracts shared across all NeuroRoute pipeline modules."""

from datetime import datetime, timezone
from typing import Any, Literal, Optional
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator


def _utc_now() -> datetime:
    """Return the current UTC timestamp."""
    return datetime.now(timezone.utc)


def _new_uuid() -> str:
    """Return a new UUID4 string."""
    return str(uuid4())


class Query(BaseModel):
    """Incoming user request assigned a unique ID and timestamp."""

    query_id: str = Field(default_factory=_new_uuid)
    text: str = Field(..., min_length=1)
    image_ref: Optional[str] = None
    created_at: datetime = Field(default_factory=_utc_now)

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        """Reject empty or whitespace-only query strings."""
        if not value.strip():
            raise ValueError("Query text must not be empty.")
        return value


class Features(BaseModel):
    """Estimated complexity, risk, and capability signals for a query."""

    length_chars: int = Field(..., ge=0)
    length_words: int = Field(..., ge=0)
    has_numbers: bool
    has_math_operators: bool
    risk_score: float = Field(..., ge=0.0, le=1.0)
    difficulty_score: float = Field(..., ge=0.0, le=1.0)
    needs_retrieval: bool
    needs_tool: bool
    needs_vision: bool
    predicted_tier: Literal["easy", "moderate", "high_risk"]


class Budget(BaseModel):
    """Per-query compute limits enforced by the router and escalation controller."""

    max_tokens: int = Field(..., gt=0)
    max_latency_ms: int = Field(..., gt=0)
    max_cost: float = Field(..., ge=0.0)


class Step(BaseModel):
    """Single node in an execution plan DAG."""

    step_id: str = Field(..., min_length=1)
    type: Literal["retrieve", "generate", "tool", "verify"]
    component: str = Field(..., min_length=1)
    depends_on: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)


class Plan(BaseModel):
    """Directed execution plan and budget produced for a query."""

    plan_id: str = Field(default_factory=_new_uuid)
    query_id: str = Field(..., min_length=1)
    steps: list[Step] = Field(default_factory=list)
    budget: Budget
    version: int = Field(default=1, ge=1)
    router_name: str = Field(..., min_length=1)
    route_reason: Optional[str] = None


class StepResult(BaseModel):
    """Observed output, latency, token counts, and notional cost for one step."""

    step_id: str = Field(..., min_length=1)
    plan_id: str = Field(..., min_length=1)
    output: str
    latency_ms: float = Field(..., ge=0.0)
    input_tokens: int = Field(..., ge=0)
    output_tokens: int = Field(..., ge=0)
    cost: float = Field(..., ge=0.0)
    error: Optional[str] = None


class ConfidenceReport(BaseModel):
    """Multi-signal confidence score and stop/escalate decision."""

    score: float = Field(..., ge=0.0, le=1.0)
    signals: dict[str, float] = Field(default_factory=dict)
    decision: Literal["return", "escalate", "stop_low_confidence"]
    reason: str


class Trace(BaseModel):
    """Full end-to-end execution trace shared across baselines and NeuroRoute."""

    pipeline_name: str = Field(..., min_length=1)
    query: Query
    features: Optional[Features] = None
    plans: list[Plan] = Field(default_factory=list)
    step_results: list[StepResult] = Field(default_factory=list)
    confidence_reports: list[ConfidenceReport] = Field(default_factory=list)
    final_answer: str = ""
    final_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    total_cost: float = Field(default=0.0, ge=0.0)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    routing_overhead_ms: float = Field(default=0.0, ge=0.0)
    correct: Optional[bool] = None
    created_at: datetime = Field(default_factory=_utc_now)

    def recompute_totals(self) -> None:
        """Recompute total_cost and total_latency_ms (step latencies + routing overhead)."""
        self.total_cost = sum(result.cost for result in self.step_results)
        self.total_latency_ms = (
            sum(result.latency_ms for result in self.step_results)
            + self.routing_overhead_ms
        )


class RetrievedPassage(BaseModel):
    """Single passage returned by dense vector retrieval."""

    passage_id: str
    title: str
    text: str
    score: float


class RetrievalResult(BaseModel):
    """Ranked retrieval passages, timing, and embedding model metadata."""

    passages: list[RetrievedPassage] = Field(default_factory=list)
    latency_ms: float = Field(..., ge=0.0)
    embedding_model: str

