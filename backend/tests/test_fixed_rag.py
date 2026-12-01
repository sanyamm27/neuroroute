"""Offline tests for retrieve step execution, dependency handling, and fixed_rag."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.config import settings
from app.executor.prompts import DEFAULT_SYSTEM_PROMPT, RAG_SYSTEM
from app.executor.runner import run_plan
from app.llm.mock import MockLLMClient
from app.main import app
from app.retrieval.embedder import HashingEmbedder
from app.retrieval.index import DenseIndex
from app.retrieval.service import _CACHE, retrieve
from app.schemas import Budget, Plan, Query, Step
from app.telemetry.store import get_trace

_TEST_PASSAGES = [
    {
        "passage_id": "p000000",
        "title": "Nikola Tesla",
        "text": "Nikola Tesla invented the alternating current induction motor.",
    },
    {
        "passage_id": "p000001",
        "title": "Marie Curie",
        "text": "Marie Curie discovered polonium and radium and won two Nobel Prizes.",
    },
    {
        "passage_id": "p000002",
        "title": "Alan Turing",
        "text": "Alan Turing formalized computation with the Turing machine.",
    },
    {
        "passage_id": "p000003",
        "title": "Ada Lovelace",
        "text": "Ada Lovelace wrote the first published algorithm for Babbage's Analytical Engine.",
    },
]


@pytest.fixture()
def offline_rag_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Set up an isolated tmp_path DB and offline HashingEmbedder+DenseIndex retriever."""
    _CACHE.clear()
    db_path = tmp_path / "test_rag.db"
    monkeypatch.setattr(settings, "db_path", db_path)
    monkeypatch.setattr(settings, "llm_mock", True)
    monkeypatch.setattr(settings, "retrieval_top_k", 2)
    monkeypatch.setattr(settings, "warmup_retriever", False)

    embedder = HashingEmbedder(dim=128)
    index = DenseIndex.build(_TEST_PASSAGES, embedder)

    def offline_retriever(query_text: str, top_k: int = 3, cfg=None):
        return retrieve(
            query_text,
            top_k=top_k,
            cfg=cfg,
            embedder=embedder,
            index=index,
            passages=_TEST_PASSAGES,
        )

    monkeypatch.setattr("app.executor.runner.default_retrieve", offline_retriever)
    with TestClient(app) as client:
        yield client, db_path, offline_retriever


def test_retrieve_step_output_and_top_k_param(offline_rag_env) -> None:
    """retrieve step outputs valid JSON passages with scores, latency, and honors top_k."""
    _, _, offline_retriever = offline_rag_env
    query = Query(text="Who won Nobel Prizes for radium?")
    plan = Plan(
        query_id=query.query_id,
        steps=[
            Step(
                step_id="step-1",
                type="retrieve",
                component="retriever",
                depends_on=[],
                params={"top_k": 2},
            )
        ],
        budget=Budget(max_tokens=512, max_latency_ms=5000, max_cost=0.1),
        router_name="test_retrieve",
    )

    results = run_plan(plan, query, retriever=offline_retriever)
    assert len(results) == 1
    res = results[0]
    assert res.error is None
    assert res.cost == 0.0
    assert res.input_tokens == 0
    assert res.output_tokens == 0
    assert res.latency_ms >= 0.0

    parsed = json.loads(res.output)
    assert len(parsed) == 2
    assert parsed[0]["passage_id"] == "p000001"
    assert isinstance(parsed[0]["score"], float)


def test_generate_after_retrieve_uses_rag_prompt_and_system(
    offline_rag_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Generate step depending on retrieve formats context and uses RAG_SYSTEM."""
    _, _, offline_retriever = offline_rag_env
    mock_medium = MockLLMClient(role="medium")
    monkeypatch.setattr("app.executor.runner.get_client", lambda role, cfg=None: mock_medium)

    query = Query(text="Who formalized computation?")
    plan = Plan(
        query_id=query.query_id,
        steps=[
            Step(
                step_id="step-1",
                type="retrieve",
                component="retriever",
                depends_on=[],
                params={"top_k": 1},
            ),
            Step(
                step_id="step-2",
                type="generate",
                component="medium_llm",
                depends_on=["step-1"],
            ),
        ],
        budget=Budget(max_tokens=512, max_latency_ms=5000, max_cost=0.1),
        router_name="fixed_rag",
    )

    results = run_plan(plan, query, retriever=offline_retriever)
    assert len(results) == 2
    assert results[1].error is None
    assert mock_medium.last_system == RAG_SYSTEM
    assert mock_medium.last_prompt is not None
    assert "Context:\n[1] Alan Turing: Alan Turing formalized computation" in mock_medium.last_prompt
    assert "Question: Who formalized computation?" in mock_medium.last_prompt


def test_post_query_fixed_rag_end_to_end(
    offline_rag_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /query with fixed_rag persists 2 step results, populates retrieved, and uses medium role."""
    client, db_path, _ = offline_rag_env
    used_models: list[str] = []

    def spy_get_client(role: str, cfg=None):
        _ = cfg
        m = MockLLMClient(role=role)
        used_models.append(m.model)
        return m

    monkeypatch.setattr("app.executor.runner.get_client", spy_get_client)

    response = client.post(
        "/query",
        json={"text": "Who invented the AC induction motor?", "pipeline": "fixed_rag"},
    )
    assert response.status_code == 200
    data = response.json()

    assert data["pipeline_name"] == "fixed_rag"
    assert data["answer"] == "mock answer"
    assert data["error"] is None
    assert used_models == ["mock-medium"]
    assert len(data["steps"]) == 2
    assert len(data["retrieved"]) == 2
    assert data["retrieved"][0]["passage_id"] == "p000000"
    assert data["retrieved"][0]["title"] == "Nikola Tesla"
    assert isinstance(data["retrieved"][0]["score"], float)

    saved = get_trace(data["query_id"], pipeline_name="fixed_rag", db_path=db_path)
    assert saved is not None
    assert len(saved.plans) == 1
    assert len(saved.step_results) == 2
    assert saved.total_cost == pytest.approx(sum(r.cost for r in saved.step_results))
    assert saved.total_latency_ms == pytest.approx(
        sum(r.latency_ms for r in saved.step_results)
    )


def test_missing_index_skips_generate_step_and_returns_200(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retrieval failure saves trace, skips step-2 with dependency error, and returns HTTP 200."""
    _CACHE.clear()
    db_path = tmp_path / "missing_idx.db"
    monkeypatch.setattr(settings, "db_path", db_path)
    monkeypatch.setattr(settings, "llm_mock", True)
    monkeypatch.setattr(settings, "corpus_path", tmp_path / "no_corpus.jsonl")
    monkeypatch.setattr(settings, "index_dir", tmp_path / "no_index")

    with TestClient(app) as client:
        response = client.post(
            "/query",
            json={"text": "Any question", "pipeline": "fixed_rag"},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["answer"] == ""
    assert data["retrieved"] == []
    assert data["error"] is not None
    assert len(data["steps"]) == 2
    assert data["steps"][0]["error"] is not None
    assert data["steps"][1]["error"] == "dependency step-1 failed"

    saved = get_trace(data["query_id"], pipeline_name="fixed_rag", db_path=db_path)
    assert saved is not None
    assert saved.final_answer == ""
    assert saved.step_results[1].error == "dependency step-1 failed"


def test_cyclic_plan_does_not_hang_or_crash() -> None:
    """Cyclic depends_on returns error StepResults without hanging or raising."""
    query = Query(text="Cycle check")
    plan = Plan(
        query_id=query.query_id,
        steps=[
            Step(
                step_id="step-a",
                type="generate",
                component="small_llm",
                depends_on=["step-b"],
            ),
            Step(
                step_id="step-b",
                type="generate",
                component="small_llm",
                depends_on=["step-a"],
            ),
        ],
        budget=Budget(max_tokens=256, max_latency_ms=1000, max_cost=0.05),
        router_name="cyclic",
    )

    results = run_plan(plan, query)
    assert len(results) == 2
    assert all(res.error is not None for res in results)
    assert all(res.output == "" for res in results)


def test_always_small_and_always_large_unchanged(
    offline_rag_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    """always_small and always_large keep plain prompt, DEFAULT_SYSTEM_PROMPT, and empty retrieved."""
    client, _, _ = offline_rag_env
    mocks: dict[str, MockLLMClient] = {}

    def spy_get_client(role: str, cfg=None):
        _ = cfg
        m = MockLLMClient(role=role)
        mocks[role] = m
        return m

    monkeypatch.setattr("app.executor.runner.get_client", spy_get_client)

    r_small = client.post("/query", json={"text": "Hi small", "pipeline": "always_small"})
    assert r_small.status_code == 200
    assert r_small.json()["retrieved"] == []
    assert mocks["small"].last_prompt == "Hi small"
    assert mocks["small"].last_system == DEFAULT_SYSTEM_PROMPT

    r_large = client.post("/query", json={"text": "Hi large", "pipeline": "always_large"})
    assert r_large.status_code == 200
    assert r_large.json()["retrieved"] == []
    assert mocks["large"].last_prompt == "Hi large"
    assert mocks["large"].last_system == DEFAULT_SYSTEM_PROMPT
