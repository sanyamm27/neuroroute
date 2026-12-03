"""Integration and unit tests for fixed baseline pipelines, executor, and API routes."""

from pathlib import Path
from typing import Optional

from fastapi.testclient import TestClient
import pytest

from app.config import settings
from app.executor.runner import run_plan
from app.llm.base import LLMResponse
from app.llm.mock import MockLLMClient
from app.main import app
from app.schemas import Budget, Plan, Query, Step
from app.telemetry.store import get_trace


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide a FastAPI TestClient wired to LLM_MOCK=true and an isolated tmp_path DB."""
    db_path = tmp_path / "test_gateway.db"
    monkeypatch.setattr(settings, "db_path", db_path)
    monkeypatch.setattr(settings, "llm_mock", True)
    monkeypatch.setattr(settings, "warmup_retriever", False)
    with TestClient(app) as client:
        yield client, db_path


def test_post_query_always_small_persists_trace(api_client) -> None:
    """POST /query with always_small returns 200 and saves 1 plan and 1 step_result."""
    client, db_path = api_client
    response = client.post(
        "/query",
        json={"text": "What is the boiling point of water?", "pipeline": "always_small"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["pipeline_name"] == "always_small"
    assert data["answer"] == "mock answer"
    assert data["input_tokens"] > 0
    assert data["output_tokens"] > 0
    assert data["total_cost"] >= 0.0
    assert data["total_latency_ms"] >= 0.0
    assert data["error"] is None
    assert len(data["steps"]) == 1
    assert data["steps"][0]["component"] == "small_llm"

    saved = get_trace(data["query_id"], pipeline_name="always_small", db_path=db_path)
    assert saved is not None
    assert len(saved.plans) == 1
    assert len(saved.step_results) == 1
    assert saved.final_answer == "mock answer"
    assert saved.total_cost == pytest.approx(
        sum(r.cost for r in saved.step_results)
    )
    assert saved.total_latency_ms == pytest.approx(
        sum(r.latency_ms for r in saved.step_results)
    )


def test_always_large_uses_large_role_mock(api_client, monkeypatch: pytest.MonkeyPatch) -> None:
    """always_large resolves the large LLM role (mock-large model name)."""
    client, db_path = api_client
    observed_models: list[str] = []

    def spy_get_client(role: str, cfg=None):
        _ = cfg
        mock_client = MockLLMClient(role=role)
        observed_models.append(mock_client.model)
        return mock_client

    monkeypatch.setattr("app.executor.runner.get_client", spy_get_client)

    response = client.post(
        "/query",
        json={"text": "Explain general relativity.", "pipeline": "always_large"},
    )

    assert response.status_code == 200
    data = response.json()
    assert observed_models == ["mock-large"]
    assert data["steps"][0]["component"] == "large_llm"

    saved = get_trace(data["query_id"], pipeline_name="always_large", db_path=db_path)
    assert saved is not None
    assert saved.plans[0].router_name == "always_large"
    assert saved.plans[0].steps[0].component == "large_llm"


def test_unknown_pipeline_and_blank_text_return_422(api_client) -> None:
    """Invalid pipeline names and blank query strings are rejected with HTTP 422."""
    client, _ = api_client

    bad_pipeline = client.post(
        "/query",
        json={"text": "Hello", "pipeline": "nonexistent_pipeline"},
    )
    assert bad_pipeline.status_code == 422
    assert "Unknown pipeline" in bad_pipeline.json()["detail"]

    blank_text = client.post(
        "/query",
        json={"text": "   ", "pipeline": "always_small"},
    )
    assert blank_text.status_code == 422


def test_failing_llm_client_returns_200_with_error_and_saves_trace(
    api_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LLM failures still persist the Trace and return HTTP 200 with error populated."""
    client, db_path = api_client

    class FailingLLMClient:
        def generate(
            self,
            prompt: str,
            system: Optional[str] = None,
            max_tokens: int = 512,
            temperature: float = 0.0,
        ) -> LLMResponse:
            _ = (prompt, system, max_tokens, temperature)
            return LLMResponse(
                text="",
                role="small",
                model="mock-small",
                input_tokens=0,
                output_tokens=0,
                usage_estimated=False,
                latency_ms=4.2,
                cost=0.0,
                error="Simulated upstream 503 error",
            )

    monkeypatch.setattr("app.executor.runner.get_client", lambda role, cfg=None: FailingLLMClient())

    response = client.post(
        "/query",
        json={"text": "Will this fail gracefully?", "pipeline": "always_small"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == ""
    assert data["error"] == "Simulated upstream 503 error"
    assert data["steps"][0]["error"] == "Simulated upstream 503 error"

    saved = get_trace(data["query_id"], db_path=db_path)
    assert saved is not None
    assert saved.final_answer == ""
    assert saved.step_results[0].error == "Simulated upstream 503 error"


def test_get_traces_filters_and_respects_limit(api_client) -> None:
    """GET /traces filters by pipeline_name and honors the limit parameter."""
    client, _ = api_client

    client.post("/query", json={"text": "Q1", "pipeline": "always_small"})
    client.post("/query", json={"text": "Q2", "pipeline": "always_small"})
    client.post("/query", json={"text": "Q3", "pipeline": "always_large"})

    small_resp = client.get("/traces", params={"pipeline_name": "always_small"})
    assert small_resp.status_code == 200
    small_list = small_resp.json()
    assert len(small_list) == 2
    assert all(item["pipeline_name"] == "always_small" for item in small_list)

    limited_resp = client.get("/traces", params={"limit": 2})
    assert limited_resp.status_code == 200
    assert len(limited_resp.json()) == 2


def test_get_trace_by_id_and_404_for_unknown(api_client) -> None:
    """GET /traces/{query_id} returns full Trace JSON and 404 when missing."""
    client, _ = api_client

    created = client.post(
        "/query",
        json={"text": "Check trace detail endpoint.", "pipeline": "always_small"},
    ).json()
    query_id = created["query_id"]

    detail = client.get(f"/traces/{query_id}")
    assert detail.status_code == 200
    body = detail.json()
    assert body["query"]["query_id"] == query_id
    assert body["pipeline_name"] == "always_small"
    assert len(body["plans"]) == 1
    assert len(body["step_results"]) == 1

    missing = client.get("/traces/does-not-exist")
    assert missing.status_code == 404


def test_run_plan_verify_without_answer_returns_error() -> None:
    """run_plan returns a clean error for standalone verify steps with no candidate answer."""
    query = Query(text="Verify this claim.")
    plan = Plan(
        query_id=query.query_id,
        steps=[
            Step(
                step_id="step-verify",
                type="verify",
                component="verifier_llm",
                depends_on=[],
            )
        ],
        budget=Budget(max_tokens=256, max_latency_ms=1000, max_cost=0.05),
        router_name="test_plan",
    )

    results = run_plan(plan, query)
    assert len(results) == 1
    assert results[0].output == ""
    assert results[0].error == "no generated answer to verify"


def test_trace_totals_match_step_sums(api_client, monkeypatch: pytest.MonkeyPatch) -> None:
    """total_cost and total_latency_ms equal exact sums over executed step_results."""
    client, db_path = api_client

    class PricedMockClient:
        def generate(
            self,
            prompt: str,
            system: Optional[str] = None,
            max_tokens: int = 512,
            temperature: float = 0.0,
        ) -> LLMResponse:
            _ = (prompt, system, max_tokens, temperature)
            return LLMResponse(
                text="42",
                role="small",
                model="mock-small",
                input_tokens=12,
                output_tokens=3,
                usage_estimated=True,
                latency_ms=17.5,
                cost=0.0025,
                error=None,
            )

    monkeypatch.setattr("app.executor.runner.get_client", lambda role, cfg=None: PricedMockClient())

    response = client.post(
        "/query",
        json={"text": "Answer everything", "pipeline": "always_small"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["total_cost"] == pytest.approx(0.0025)
    assert data["total_latency_ms"] == pytest.approx(17.5)

    saved = get_trace(data["query_id"], db_path=db_path)
    assert saved is not None
    assert saved.total_cost == pytest.approx(sum(r.cost for r in saved.step_results))
    assert saved.total_latency_ms == pytest.approx(sum(r.latency_ms for r in saved.step_results))
