"""Offline unit and integration tests for the rules-based router and probe flow."""

import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.config import load_settings, settings
from app.estimator.features import estimate
from app.gateway.service import handle_query
from app.main import app
from app.router.constants import DIFFICULTY_LARGE, DIFFICULTY_MEDIUM, PROBE_SCORE_THRESHOLD
from app.router.rules import build_adaptive_plan, needs_probe
from app.schemas import Features, Query, RetrievalResult, RetrievedPassage, Trace
from app.telemetry.db import init_db
from app.telemetry.store import get_trace


def _make_fake_retriever(score: float, latency_ms: float = 12.0, raise_exc: bool = False):
    """Build an injectable offline retriever counting invocations."""
    calls = {"count": 0}

    def fake_retriever(query_text: str, top_k: int = 3, cfg=None) -> RetrievalResult:
        _ = (query_text, cfg)
        calls["count"] += 1
        if raise_exc:
            raise FileNotFoundError("Simulated missing index for probe failure test")
        passages = [
            RetrievedPassage(
                passage_id="p000001",
                title="Test Article",
                text="Relevant test passage body.",
                score=score,
            )
        ][:top_k]
        return RetrievalResult(
            passages=passages,
            latency_ms=latency_ms,
            embedding_model="fake-offline",
        )

    return fake_retriever, calls


def test_calculation_plan_tool_then_small_no_probe() -> None:
    """Calculation query routes to [calculator, small_llm] with no probe."""
    query = Query(text="What is 15% of 240?")
    features = estimate(query.text)
    assert features.needs_tool is True
    assert needs_probe(features) is False

    plan = build_adaptive_plan(query, features)
    assert plan.router_name == "rules"
    assert [(s.type, s.component) for s in plan.steps] == [
        ("tool", "calculator"),
        ("generate", "small_llm"),
    ]
    assert plan.steps[1].depends_on == [plan.steps[0].step_id]


def test_high_risk_plan_routes_to_large_with_optional_retrieval() -> None:
    """High-risk queries route to large_llm, adding retrieve only if needs_retrieval."""
    q_plain = Query(text="Is it safe to take ibuprofen with alcohol?")
    f_plain = estimate(q_plain.text)
    assert f_plain.predicted_tier == "high_risk"
    assert f_plain.needs_retrieval is False
    assert needs_probe(f_plain) is False

    plan_plain = build_adaptive_plan(q_plain, f_plain)
    assert [(s.type, s.component) for s in plan_plain.steps] == [
        ("generate", "large_llm")
    ]

    q_doc = Query(text="According to the document, can I take aspirin after surgery?")
    f_doc = estimate(q_doc.text)
    assert f_doc.predicted_tier == "high_risk"
    assert f_doc.needs_retrieval is True

    plan_doc = build_adaptive_plan(q_doc, f_doc)
    assert [(s.type, s.component) for s in plan_doc.steps] == [
        ("retrieve", "retriever"),
        ("generate", "large_llm"),
    ]


def test_needs_retrieval_plan_routes_to_retriever_and_medium_no_probe() -> None:
    """SQuAD-style factoid flagged needs_retrieval skips probe and uses 1 plan."""
    query = Query(text="Which NFL team represented the AFC at Super Bowl 50?")
    features = estimate(query.text)
    assert features.needs_retrieval is True
    assert needs_probe(features) is False

    plan = build_adaptive_plan(query, features)
    assert [(s.type, s.component) for s in plan.steps] == [
        ("retrieve", "retriever"),
        ("generate", "medium_llm"),
    ]


def test_low_probe_score_runs_two_plans_and_falls_back_to_small(tmp_path: Path) -> None:
    """Low probe score produces probe v1 + final v2 on small_llm."""
    db_path = tmp_path / "probe_low.db"
    init_db(db_path)
    cfg = load_settings()
    cfg.db_path = db_path
    cfg.llm_mock = True

    low_score = max(0.0, PROBE_SCORE_THRESHOLD - 0.15)
    fake_retriever, calls = _make_fake_retriever(score=low_score, latency_ms=11.0)

    trace = handle_query(
        "Tell me a joke.",
        pipeline_name="neuroroute_rules",
        cfg=cfg,
        retriever=fake_retriever,
    )

    assert calls["count"] == 1
    assert len(trace.plans) == 2
    assert trace.plans[0].router_name == "rules_probe"
    assert trace.plans[0].version == 1
    assert trace.plans[1].router_name == "rules"
    assert trace.plans[1].version == 2
    assert [(s.type, s.component) for s in trace.plans[1].steps] == [
        ("generate", "small_llm")
    ]
    assert len(trace.step_results) == 2
    assert trace.step_results[0].step_id == "probe-1"


def test_high_probe_score_reuses_retriever_once_with_zero_second_latency(
    tmp_path: Path,
) -> None:
    """High probe score triggers [retrieve, generate] while calling retriever only once."""
    db_path = tmp_path / "probe_high.db"
    init_db(db_path)
    cfg = load_settings()
    cfg.db_path = db_path
    cfg.llm_mock = True
    cfg.max_escalations = 0

    high_score = min(1.0, PROBE_SCORE_THRESHOLD + 0.25)
    fake_retriever, calls = _make_fake_retriever(score=high_score, latency_ms=14.0)

    trace = handle_query(
        "What are the little tentacles that cydippids have called?",
        pipeline_name="neuroroute_rules",
        cfg=cfg,
        retriever=fake_retriever,
    )

    assert calls["count"] == 1
    assert len(trace.plans) == 2
    assert [(s.type, s.component) for s in trace.plans[1].steps] == [
        ("retrieve", "retriever"),
        ("generate", "medium_llm"),
    ]
    # step_results: [probe-1, step-1 (reused retrieve), step-2 (generate)]
    assert len(trace.step_results) == 3
    assert trace.step_results[0].latency_ms == pytest.approx(14.0)
    assert trace.step_results[1].latency_ms == pytest.approx(0.0)


def test_difficulty_routing_without_retrieval() -> None:
    """Rule 4 picks large_llm >= DIFFICULTY_LARGE and medium_llm >= DIFFICULTY_MEDIUM."""
    query = Query(text="Synthetic difficulty check")

    feat_mid = Features(
        length_chars=100,
        length_words=20,
        has_numbers=False,
        has_math_operators=False,
        risk_score=0.0,
        difficulty_score=DIFFICULTY_MEDIUM,
        needs_retrieval=False,
        needs_tool=False,
        needs_vision=False,
        predicted_tier="moderate",
    )
    plan_mid = build_adaptive_plan(query, feat_mid, probe_score=0.1, version=2)
    assert [(s.type, s.component) for s in plan_mid.steps] == [
        ("generate", "medium_llm")
    ]

    feat_high = feat_mid.model_copy(update={"difficulty_score": DIFFICULTY_LARGE})
    plan_high = build_adaptive_plan(query, feat_high, probe_score=0.1, version=2)
    assert [(s.type, s.component) for s in plan_high.steps] == [
        ("generate", "large_llm")
    ]


def test_probe_failure_falls_back_to_rule_4_and_returns_200(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Probe retriever failure falls back to rule 4, mentions failure, and returns HTTP 200."""
    db_path = tmp_path / "probe_fail.db"
    monkeypatch.setattr(settings, "db_path", db_path)
    monkeypatch.setattr(settings, "llm_mock", True)
    monkeypatch.setattr(settings, "warmup_retriever", False)

    failing_retriever, _ = _make_fake_retriever(score=0.0, raise_exc=True)
    monkeypatch.setattr("app.gateway.service.default_retrieve", failing_retriever)

    with TestClient(app) as client:
        resp = client.post(
            "/query",
            json={"text": "Tell me a joke.", "pipeline": "neuroroute_rules"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["plan_versions"] == 2
    assert "probe failed" in body["route_reason"].lower()
    assert body["probe_score"] is None
    assert body["answer"] == "mock answer"


def test_routing_overhead_persists_and_adds_to_total_latency(tmp_path: Path) -> None:
    """routing_overhead_ms is stored, included in total_latency_ms, and round-trips."""
    db_path = tmp_path / "overhead.db"
    init_db(db_path)
    cfg = load_settings()
    cfg.db_path = db_path
    cfg.llm_mock = True

    fake_retriever, _ = _make_fake_retriever(score=0.1)
    trace = handle_query(
        "What is 12 plus 30?",
        pipeline_name="neuroroute_rules",
        cfg=cfg,
        retriever=fake_retriever,
    )

    expected_latency = sum(r.latency_ms for r in trace.step_results) + trace.routing_overhead_ms
    assert trace.routing_overhead_ms >= 0.0
    assert trace.total_latency_ms == pytest.approx(expected_latency)

    loaded = get_trace(trace.query.query_id, pipeline_name="neuroroute_rules", db_path=db_path)
    assert loaded is not None
    assert loaded.routing_overhead_ms == pytest.approx(trace.routing_overhead_ms)
    assert loaded.total_latency_ms == pytest.approx(trace.total_latency_ms)


def test_legacy_trace_json_without_new_fields_loads() -> None:
    """Traces serialized before Task 9 (without route_reason/routing_overhead_ms) still load."""
    legacy_payload = {
        "pipeline_name": "always_small",
        "query": {"query_id": "q-legacy", "text": "Hello", "image_ref": None},
        "features": None,
        "plans": [
            {
                "plan_id": "p-legacy",
                "query_id": "q-legacy",
                "steps": [
                    {
                        "step_id": "step-1",
                        "type": "generate",
                        "component": "small_llm",
                        "depends_on": [],
                        "params": {},
                    }
                ],
                "budget": {"max_tokens": 1024, "max_latency_ms": 10000, "max_cost": 0.1},
                "version": 1,
                "router_name": "always_small",
            }
        ],
        "step_results": [],
        "confidence_reports": [],
        "final_answer": "Hi!",
        "final_confidence": None,
        "total_cost": 0.0,
        "total_latency_ms": 1.0,
        "correct": None,
    }
    trace = Trace.model_validate_json(json.dumps(legacy_payload))
    assert trace.routing_overhead_ms == 0.0
    assert trace.plans[0].route_reason is None


def test_post_query_neuroroute_rules_and_get_pipelines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /query returns new adaptive fields and GET /pipelines lists all pipelines."""
    db_path = tmp_path / "api_rules.db"
    monkeypatch.setattr(settings, "db_path", db_path)
    monkeypatch.setattr(settings, "llm_mock", True)
    monkeypatch.setattr(settings, "warmup_retriever", False)

    fake_retriever, _ = _make_fake_retriever(score=0.2)
    monkeypatch.setattr("app.gateway.service.default_retrieve", fake_retriever)

    with TestClient(app) as client:
        pipes_resp = client.get("/pipelines")
        assert pipes_resp.status_code == 200
        assert set(pipes_resp.json()) == {
            "always_small",
            "always_large",
            "fixed_rag",
            "neuroroute_rules",
        }

        bad_resp = client.post("/query", json={"text": "Hi", "pipeline": "invalid_pipe"})
        assert bad_resp.status_code == 422

        ok_resp = client.post(
            "/query",
            json={"text": "Tell me a joke.", "pipeline": "neuroroute_rules"},
        )
        assert ok_resp.status_code == 200
        data = ok_resp.json()
        assert data["pipeline_name"] == "neuroroute_rules"
        assert data["features"]["predicted_tier"] == "easy"
        assert data["route_reason"] is not None
        assert data["plan_versions"] == 2
        assert data["routing_overhead_ms"] >= 0.0
        assert data["probe_score"] == pytest.approx(0.2)
