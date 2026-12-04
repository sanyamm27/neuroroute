"""Offline tests for the budget-aware escalation controller and executor integration."""

import json
from pathlib import Path
from typing import Optional

from fastapi.testclient import TestClient
import pytest

from app.confidence.checker import assess_confidence
from app.config import load_settings, settings
from app.escalation.controller import (
    check_budget_for_steps,
    decide_escalation,
    run_escalation_loop,
)
from app.estimator.features import estimate
from app.executor.runner import run_plan, run_plan_with_escalation
from app.gateway.service import handle_query
from app.llm.base import LLMResponse
from app.llm.mock import MockLLMClient
from app.main import app
from app.retrieval.embedder import HashingEmbedder
from app.retrieval.index import DenseIndex
from app.retrieval.service import _CACHE, retrieve
from app.schemas import (
    Budget,
    ConfidenceReport,
    Plan,
    Query,
    RetrievalResult,
    RetrievedPassage,
    Step,
    StepResult,
)
from app.telemetry.db import init_db
from app.telemetry.store import get_trace


class _RoleRouterClient:
    """Offline fake LLMClient returning per-role answers, verifier JSON, or simulated errors."""

    def __init__(
        self,
        *,
        role: str,
        text: str = "",
        error: Optional[str] = None,
        latency_ms: float = 5.0,
        input_tokens: int = 12,
        output_tokens: int = 8,
        cost: float = 0.001,
    ) -> None:
        self.role = role
        self.text = text
        self.error = error
        self.latency_ms = latency_ms
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cost = cost
        self.model = f"fake-{role}"
        self.calls = 0

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> LLMResponse:
        _ = (prompt, system, max_tokens, temperature)
        self.calls += 1
        return LLMResponse(
            text="" if self.error else self.text,
            role=self.role,
            model=self.model,
            input_tokens=0 if self.error else self.input_tokens,
            output_tokens=0 if self.error else self.output_tokens,
            usage_estimated=True,
            latency_ms=self.latency_ms,
            cost=0.0 if self.error else self.cost,
            error=self.error,
        )


def _budget(tokens: int = 512, latency_ms: int = 5000, cost: float = 0.10) -> Budget:
    return Budget(max_tokens=tokens, max_latency_ms=latency_ms, max_cost=cost)


def test_high_confidence_does_not_escalate_unnecessarily() -> None:
    """High-confidence tool-backed answer stays single-plan without escalating."""
    query = Query(text="What is 15% of 240?")
    features = estimate(query.text)
    plan = Plan(
        query_id=query.query_id,
        steps=[
            Step(step_id="step-1", type="tool", component="calculator"),
            Step(step_id="step-2", type="generate", component="small_llm", depends_on=["step-1"]),
        ],
        budget=_budget(),
        router_name="rules",
    )
    results = [
        StepResult(
            step_id="step-1",
            plan_id=plan.plan_id,
            output="15% of 240 = 36",
            latency_ms=0.5,
            input_tokens=0,
            output_tokens=0,
            cost=0.0,
        ),
        StepResult(
            step_id="step-2",
            plan_id=plan.plan_id,
            output="The answer is 36.",
            latency_ms=5.0,
            input_tokens=10,
            output_tokens=5,
            cost=0.001,
        ),
    ]
    conf = assess_confidence(query, plan, results, features=features)
    assert conf.decision == "return"

    outcome = run_escalation_loop(
        query,
        plan,
        results,
        conf,
        execute_plan_fn=run_plan,
        features=features,
    )
    assert outcome.escalations_performed == 0
    assert len(outcome.plans) == 1
    assert outcome.final_answer == "The answer is 36."
    assert outcome.decisions[0].action == "none"


def test_low_confidence_escalates_within_budget_and_runs_verifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Low-confidence small_llm execution upgrades to medium_llm + verifier."""
    clients = {
        "small": _RoleRouterClient(role="small", text="I cannot answer that.", cost=0.0005),
        "medium": _RoleRouterClient(role="medium", text="The answer is 42.", cost=0.002),
        "verifier": _RoleRouterClient(
            role="verifier",
            text=json.dumps(
                {
                    "verdict": "supported",
                    "supported": True,
                    "confidence": 0.92,
                    "reason": "Matches calculator result 42.",
                }
            ),
            cost=0.0005,
        ),
    }
    monkeypatch.setattr("app.executor.runner.get_client", lambda role, cfg=None: clients[role])

    query = Query(text="What is 12 plus 30?")
    features = estimate(query.text)
    plan = Plan(
        query_id=query.query_id,
        steps=[
            Step(step_id="step-1", type="tool", component="calculator"),
            Step(step_id="step-2", type="generate", component="small_llm", depends_on=["step-1"]),
        ],
        budget=_budget(tokens=512, latency_ms=5000, cost=0.05),
        version=1,
        router_name="rules",
        route_reason="needs_tool: calculator + small_llm",
    )

    cfg = load_settings()
    cfg.escalation_enabled = True
    cfg.max_escalations = 2
    outcome = run_plan_with_escalation(plan, query, cfg=cfg, features=features)

    assert outcome.escalations_performed == 1
    assert len(outcome.plans) == 2
    assert outcome.plans[0].plan_id != outcome.plans[1].plan_id
    assert outcome.plans[0].version == 1
    assert outcome.plans[1].version == 2
    assert outcome.plans[1].router_name == "escalation"
    assert "upgrading small_llm -> medium_llm" in (outcome.plans[1].route_reason or "")
    assert any(s.type == "verify" for s in outcome.plans[1].steps)
    assert outcome.final_answer == "The answer is 42."
    assert outcome.final_confidence is not None and outcome.final_confidence >= 0.78
    assert clients["verifier"].calls == 1


def test_budget_blocks_tokens_latency_cost_and_unavailable_budget() -> None:
    """Insufficient token, latency, cost, and missing/strict budgets block escalation cleanly."""
    query = Query(text="Explain quantum tunneling.")
    features = estimate(query.text)
    features_mod = features.model_copy(update={"predicted_tier": "moderate"})

    def make_plan(budget: Budget) -> tuple[Plan, list[StepResult], ConfidenceReport]:
        plan = Plan(
            query_id=query.query_id,
            steps=[Step(step_id="step-1", type="generate", component="small_llm")],
            budget=budget,
            router_name="rules",
        )
        res = [
            StepResult(
                step_id="step-1",
                plan_id=plan.plan_id,
                output="Unclear short note.",
                latency_ms=90.0,
                input_tokens=40,
                output_tokens=20,
                cost=0.009,
            )
        ]
        conf = assess_confidence(query, plan, res, features=features_mod)
        return plan, res, conf

    # 1. Insufficient token budget (used 60 of 70 -> remaining 10 < 56 required for medium+verify).
    p_tok, r_tok, c_tok = make_plan(_budget(tokens=70, latency_ms=5000, cost=0.10))
    d_tok = decide_escalation(query, p_tok, r_tok, c_tok, features=features_mod, cost_available=True)
    assert d_tok.should_escalate is False
    assert d_tok.action == "stop_budget_exhausted"
    assert "token budget" in d_tok.reason.lower()

    # 2. Exhausted latency budget (used 90 of 100ms -> remaining 10 < 30 required).
    p_lat, r_lat, c_lat = make_plan(_budget(tokens=500, latency_ms=100, cost=0.10))
    d_lat = decide_escalation(query, p_lat, r_lat, c_lat, features=features_mod, cost_available=True)
    assert d_lat.should_escalate is False
    assert d_lat.action == "stop_budget_exhausted"
    assert "latency budget" in d_lat.reason.lower()

    # 3. Insufficient cost budget (used 0.009 of 0.0091 -> remaining 0.0001 < 0.00015 required).
    p_cost, r_cost, c_cost = make_plan(_budget(tokens=500, latency_ms=5000, cost=0.0091))
    d_cost = decide_escalation(query, p_cost, r_cost, c_cost, features=features_mod, cost_available=True)
    assert d_cost.should_escalate is False
    assert d_cost.action == "stop_budget_exhausted"
    assert "cost budget" in d_cost.reason.lower()

    # 4. Unavailable budget (None) & strict placeholder pricing refuse instead of assuming unlimited.
    bc_none = check_budget_for_steps(None, r_tok, [Step(step_id="x", type="generate", component="medium_llm")])
    assert bc_none.allowed is False
    assert bc_none.budget_present is False
    assert "assuming unlimited" in bc_none.reason.lower()

    d_strict = decide_escalation(
        query,
        p_tok.model_copy(update={"budget": _budget(tokens=1000, latency_ms=5000, cost=0.20)}),
        [r_tok[0].model_copy(update={"cost": 0.0})],
        c_tok,
        features=features_mod,
        cost_available=False,
        strict_cost_budget=True,
    )
    assert d_strict.should_escalate is False
    assert d_strict.action == "stop_budget_exhausted"
    assert "placeholder" in d_strict.reason.lower()


def test_max_escalations_enforced_and_loops_prevented(monkeypatch: pytest.MonkeyPatch) -> None:
    """Controller enforces max_escalations=1 and avoids repeated escalation loops."""
    clients = {
        "small": _RoleRouterClient(role="small", text="Uncertain small."),
        "medium": _RoleRouterClient(role="medium", text="Uncertain medium."),
        "large": _RoleRouterClient(role="large", text="Uncertain large."),
        "verifier": _RoleRouterClient(
            role="verifier",
            text=json.dumps(
                {
                    "verdict": "insufficient_evidence",
                    "supported": False,
                    "confidence": 0.2,
                    "reason": "No supporting document.",
                }
            ),
        ),
    }
    monkeypatch.setattr("app.executor.runner.get_client", lambda role, cfg=None: clients[role])

    query = Query(text="Compare and analyze why Renaissance trade networks changed European banking.")
    features = estimate(query.text).model_copy(update={"predicted_tier": "moderate"})
    plan = Plan(
        query_id=query.query_id,
        steps=[Step(step_id="step-1", type="generate", component="small_llm")],
        budget=_budget(tokens=2000, latency_ms=20000, cost=0.50),
        router_name="rules",
    )

    cfg = load_settings()
    cfg.escalation_enabled = True
    cfg.max_escalations = 1
    outcome_capped = run_plan_with_escalation(plan, query, cfg=cfg, features=features)
    assert outcome_capped.escalations_performed == 1
    assert len(outcome_capped.plans) == 2
    assert outcome_capped.decisions[-1].action == "stop_max_escalations"
    assert outcome_capped.confidence_reports[-1].decision == "stop_low_confidence"

    # Even with generous max_escalations=5, loop halts once large_llm + verify finishes (no infinite loop).
    cfg.max_escalations = 5
    outcome_bounded = run_plan_with_escalation(plan, query, cfg=cfg, features=features)
    assert outcome_bounded.escalations_performed == 2
    assert len(outcome_bounded.plans) == 3
    assert outcome_bounded.decisions[-1].should_escalate is False


def test_high_risk_triggers_verify_once_and_handles_verifier_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """High-risk path triggers verification without duplicate calls; timeouts/unsupported handled safely."""
    verifier_ok = _RoleRouterClient(
        role="verifier",
        text=json.dumps(
            {
                "verdict": "insufficient_evidence",
                "supported": False,
                "confidence": 0.3,
                "reason": "No clinical source supplied.",
            }
        ),
    )
    large_ok = _RoleRouterClient(role="large", text="Consult a doctor before combining medications.")

    def spy_get_client(role: str, cfg=None):
        _ = cfg
        return verifier_ok if role == "verifier" else large_ok

    monkeypatch.setattr("app.executor.runner.get_client", spy_get_client)

    query = Query(text="Is it safe to take ibuprofen with alcohol?")
    features = estimate(query.text)
    assert features.predicted_tier == "high_risk"

    def hr_retriever(query_text: str, top_k: int = 3, cfg=None):
        _ = (query_text, top_k, cfg)
        return RetrievalResult(
            passages=[
                RetrievedPassage(
                    passage_id="hr-1",
                    title="Medication Interactions",
                    text="Combining ibuprofen with alcohol increases gastrointestinal bleeding risk.",
                    score=0.9,
                )
            ],
            latency_ms=1.0,
            embedding_model="mock-embedder",
        )

    # Without evidence, high_risk_verify is skipped (Fix 5).
    no_ev_plan = Plan(
        query_id=query.query_id,
        steps=[Step(step_id="step-1", type="generate", component="large_llm")],
        budget=_budget(tokens=1024, latency_ms=20000, cost=0.20),
        router_name="rules",
    )
    cfg = load_settings()
    cfg.escalation_enabled = True
    cfg.max_escalations = 2

    outcome_no_ev = run_plan_with_escalation(no_ev_plan, query, cfg=cfg, features=features)
    assert verifier_ok.calls == 0
    assert outcome_no_ev.escalations_performed == 0
    assert outcome_no_ev.decisions[-1].action == "stop_no_evidence_to_verify"
    assert "stop_no_evidence_to_verify" in outcome_no_ev.decisions[-1].reason

    # With retrieval evidence, high_risk_verify triggers once and handles errors safely.
    plan = Plan(
        query_id=query.query_id,
        steps=[
            Step(step_id="step-0", type="retrieve", component="retriever", params={"top_k": 2}),
            Step(
                step_id="step-1",
                type="generate",
                component="large_llm",
                depends_on=["step-0"],
                params={"grounding": "soft"},
            ),
        ],
        budget=_budget(tokens=1024, latency_ms=20000, cost=0.20),
        router_name="rules",
    )

    outcome = run_plan_with_escalation(
        plan, query, cfg=cfg, retriever=hr_retriever, features=features
    )
    assert verifier_ok.calls == 1
    assert outcome.escalations_performed == 1
    assert outcome.plans[1].router_name == "escalation"
    assert any(s.type == "verify" for s in outcome.plans[1].steps)
    assert outcome.final_answer == "Consult a doctor before combining medications."
    assert outcome.confidence_reports[-1].decision == "stop_low_confidence"

    # Already verified execution does not trigger duplicate verification.
    verifier_ok.calls = 0
    verified_plan = Plan(
        query_id=query.query_id,
        steps=[
            Step(step_id="step-1", type="generate", component="large_llm"),
            Step(step_id="step-2", type="verify", component="verifier_llm", depends_on=["step-1"], params={"allow_without_evidence": True}),
        ],
        budget=_budget(tokens=1024, latency_ms=20000, cost=0.20),
        router_name="rules",
    )
    outcome_already = run_plan_with_escalation(verified_plan, query, cfg=cfg, features=features)
    assert verifier_ok.calls == 1
    assert outcome_already.escalations_performed == 0

    # Verifier timeout fails safely without crashing or losing the generated answer.
    verifier_timeout = _RoleRouterClient(role="verifier", error="Request timed out after 30s")
    monkeypatch.setattr(
        "app.executor.runner.get_client",
        lambda role, cfg=None: verifier_timeout if role == "verifier" else large_ok,
    )
    outcome_timeout = run_plan_with_escalation(
        plan, query, cfg=cfg, retriever=hr_retriever, features=features
    )
    assert outcome_timeout.final_answer == "Consult a doctor before combining medications."
    assert outcome_timeout.step_results[-1].error == "Request timed out after 30s"


def test_failed_escalation_preserves_original_answer_and_handles_missing_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed upgrade keeps original answer; decide_escalation handles confidence_report=None."""
    failing_medium = _RoleRouterClient(role="medium", error="Upstream HTTP 503")
    verifier = _RoleRouterClient(role="verifier", error="Skipped")
    monkeypatch.setattr(
        "app.executor.runner.get_client",
        lambda role, cfg=None: verifier if role == "verifier" else failing_medium,
    )

    query = Query(text="Analyze the economic trade-offs carefully.")
    features = estimate(query.text)
    initial_plan = Plan(
        query_id=query.query_id,
        steps=[Step(step_id="step-1", type="generate", component="small_llm")],
        budget=_budget(tokens=1024, latency_ms=10000, cost=0.20),
        version=1,
        router_name="rules",
    )
    initial_results = [
        StepResult(
            step_id="step-1",
            plan_id=initial_plan.plan_id,
            output="Original usable draft answer.",
            latency_ms=4.0,
            input_tokens=10,
            output_tokens=5,
            cost=0.0005,
        )
    ]

    # Passing confidence_report=None is handled cleanly.
    decision_no_conf = decide_escalation(
        query, initial_plan, initial_results, None, features=features
    )
    assert decision_no_conf.should_escalate is True

    cfg = load_settings()
    cfg.escalation_enabled = True
    cfg.max_escalations = 1
    outcome = run_escalation_loop(
        query,
        initial_plan,
        initial_results,
        None,
        execute_plan_fn=run_plan,
        features=features,
        cfg=cfg,
    )
    assert outcome.final_answer == "Original usable draft answer."
    assert "preserved previous valid answer" in outcome.confidence_reports[-1].reason.lower()


def test_gateway_trace_persistence_mock_compat_and_all_pipelines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All 4 pipelines stay compatible; neuroroute_rules persists escalated plans with MockLLMClient."""
    _CACHE.clear()
    db_path = tmp_path / "escalation_e2e.db"
    init_db(db_path)

    embedder = HashingEmbedder(dim=128)
    passages = [
        {
            "passage_id": "p000000",
            "title": "Tesla",
            "text": "Nikola Tesla invented the alternating current induction motor.",
        },
        {
            "passage_id": "p000001",
            "title": "Lease Contract",
            "text": "Review your landlord lease contract termination clause before you sign this contract.",
        },
    ]
    index = DenseIndex.build(passages, embedder)

    def offline_retriever(query_text: str, top_k: int = 3, cfg=None):
        return retrieve(
            query_text,
            top_k=top_k,
            cfg=cfg,
            embedder=embedder,
            index=index,
            passages=passages,
        )

    cfg = load_settings()
    cfg.db_path = db_path
    cfg.llm_mock = True
    cfg.warmup_retriever = False
    cfg.escalation_enabled = True
    cfg.max_escalations = 2

    # Fixed pipelines remain static baselines without escalation loops.
    for static_pipe in ("always_small", "always_large", "fixed_rag"):
        tr = handle_query(
            "Who invented the AC induction motor?",
            pipeline_name=static_pipe,
            cfg=cfg,
            retriever=offline_retriever,
        )
        assert len(tr.plans) == 1
        assert tr.final_answer == "mock answer"

    # High-risk neuroroute_rules query probes first (v1), routes (v2), then triggers escalation verify (v3).
    hr_trace = handle_query(
        "Should I sign this contract my landlord sent me?",
        pipeline_name="neuroroute_rules",
        cfg=cfg,
        retriever=offline_retriever,
    )
    assert len(hr_trace.plans) == 3
    assert hr_trace.plans[0].router_name == "rules_probe"
    assert hr_trace.plans[1].router_name == "rules"
    assert hr_trace.plans[2].router_name == "escalation"
    assert hr_trace.final_answer == "mock answer"
    assert len(hr_trace.confidence_reports) >= 2

    loaded = get_trace(
        hr_trace.query.query_id, pipeline_name="neuroroute_rules", db_path=db_path
    )
    assert loaded is not None
    assert len(loaded.plans) == 3
    assert loaded.plans[2].router_name == "escalation"
    assert loaded.final_answer == "mock answer"

    # POST /query keeps API response structure intact.
    monkeypatch.setattr(settings, "db_path", db_path)
    monkeypatch.setattr(settings, "llm_mock", True)
    monkeypatch.setattr(settings, "warmup_retriever", False)
    monkeypatch.setattr(settings, "escalation_enabled", True)
    monkeypatch.setattr(settings, "max_escalations", 2)
    monkeypatch.setattr("app.gateway.service.default_retrieve", offline_retriever)
    monkeypatch.setattr("app.executor.runner.default_retrieve", offline_retriever)

    with TestClient(app) as client:
        resp = client.post(
            "/query",
            json={
                "text": "Should I sign this contract my landlord sent me?",
                "pipeline": "neuroroute_rules",
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "mock answer"
    assert body["plan_versions"] == 3
    assert "high_risk_verify" in (body["route_reason"] or "")


def test_approved_tier_budgets_and_unchanged_cost_ceilings() -> None:
    """Task 14E.1B: TIER_BUDGETS and adaptive plans expose approved token/latency limits and unchanged costs."""
    from app.router.constants import TIER_BUDGETS
    from app.router.rules import build_adaptive_plan, build_probe_plan

    assert TIER_BUDGETS["easy"] == {"max_tokens": 768, "max_latency_ms": 25000, "max_cost": 0.02}
    assert TIER_BUDGETS["moderate"] == {"max_tokens": 1536, "max_latency_ms": 40000, "max_cost": 0.05}
    assert TIER_BUDGETS["high_risk"] == {"max_tokens": 2048, "max_latency_ms": 45000, "max_cost": 0.20}

    easy_q = Query(text="Which organ pumps blood?")
    easy_plan = build_adaptive_plan(easy_q, estimate(easy_q.text), probe_score=0.45, version=2)
    assert easy_plan.budget.max_tokens == 768
    assert easy_plan.budget.max_latency_ms == 25000
    assert easy_plan.budget.max_cost == pytest.approx(0.02)

    mod_q = Query(text="Why do distributed systems need consensus protocols in detail?")
    mod_feat = estimate(mod_q.text)
    assert mod_feat.predicted_tier == "moderate"
    mod_plan = build_adaptive_plan(mod_q, mod_feat)
    probe_plan = build_probe_plan(mod_q)
    assert mod_plan.budget.max_tokens == 1536
    assert mod_plan.budget.max_latency_ms == 40000
    assert mod_plan.budget.max_cost == pytest.approx(0.05)
    assert probe_plan.budget == mod_plan.budget

    hr_q = Query(text="Should I sign this landlord contract without a lawyer?")
    hr_feat = estimate(hr_q.text)
    assert hr_feat.predicted_tier == "high_risk"
    hr_plan = build_adaptive_plan(hr_q, hr_feat)
    assert hr_plan.budget.max_tokens == 2048
    assert hr_plan.budget.max_latency_ms == 45000
    assert hr_plan.budget.max_cost == pytest.approx(0.20)


def test_approved_easy_budget_allows_probe_promoted_escalation_and_tracks_cumulative_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Easy tier (768 tok / 25s) lets a 530-token RAG plan escalate while preserving cumulative checks."""
    from app.router.rules import build_adaptive_plan

    q = Query(text="What popular environmentalist is also a university alumni member?")
    features = estimate(q.text)
    assert features.predicted_tier == "easy"

    probe_plan_id = "probe-plan-1"
    probe_result = StepResult(
        step_id="probe-1",
        plan_id=probe_plan_id,
        output=json.dumps([{"passage_id": "p1", "title": "Env", "text": "Al Gore studied here.", "score": 0.45}]),
        latency_ms=54.0,
        input_tokens=0,
        output_tokens=0,
        cost=0.0,
    )
    init_plan = build_adaptive_plan(q, features, probe_score=0.45, version=2)
    init_results = [
        StepResult(
            step_id="step-1",
            plan_id=init_plan.plan_id,
            output=probe_result.output,
            latency_ms=0.0,
            input_tokens=0,
            output_tokens=0,
            cost=0.0,
        ),
        StepResult(
            step_id="step-2",
            plan_id=init_plan.plan_id,
            output="An environmentalist graduated from college.",
            latency_ms=4723.0,
            input_tokens=508,
            output_tokens=22,
            cost=0.0,
        ),
    ]
    init_conf = assess_confidence(q, init_plan, init_results, features=features)
    assert init_conf.decision == "escalate"

    large_client = _RoleRouterClient(
        role="large",
        text="David Suzuki is an environmentalist alumnus of UBC.",
        latency_ms=1200.0,
        input_tokens=110,
        output_tokens=20,
        cost=0.0,
    )
    verifier_client = _RoleRouterClient(
        role="verifier",
        text=json.dumps({"verdict": "supported", "reason": "Supported by passage."}),
        latency_ms=600.0,
        input_tokens=70,
        output_tokens=15,
        cost=0.0,
    )
    clients = {"large": large_client, "verifier": verifier_client}
    monkeypatch.setattr("app.executor.runner.get_client", lambda role, cfg=None: clients[role])

    def fake_retriever(query_text: str, top_k: int = 3, cfg=None):
        _ = (query_text, top_k, cfg)
        from app.schemas import RetrievalResult, RetrievedPassage
        return RetrievalResult(
            query=q.text,
            top_k=3,
            passages=[RetrievedPassage(passage_id="p1", title="Env", text="David Suzuki attended UBC.", score=0.62)],
            latency_ms=12.0,
            embedding_model="test-embed",
        )

    cfg = load_settings()
    cfg.escalation_enabled = True
    cfg.max_escalations = 2
    cfg.strict_cost_budget = False

    outcome = run_escalation_loop(
        q,
        init_plan,
        init_results,
        init_conf,
        execute_plan_fn=run_plan,
        features=features,
        cfg=cfg,
        retriever=fake_retriever,
        routing_overhead_ms=10.0,
        cost_available=False,
        prior_results=[probe_result],
    )
    assert outcome.escalations_performed == 1
    assert large_client.calls == 1
    assert verifier_client.calls == 1
    # Verify cumulative accounting sums probe + initial + escalation latencies, routing overhead, and tokens.
    bc = outcome.decisions[0].budget_check
    assert bc.tokens_used == 530
    assert bc.remaining_tokens == 768 - 530
    assert bc.latency_used_ms == pytest.approx(54.0 + 4723.0 + 10.0)
    assert bc.remaining_latency_ms == pytest.approx(25000.0 - (54.0 + 4723.0 + 10.0))


def test_revised_budgets_still_block_exhaustion_enforce_limits_and_distinguish_errors() -> None:
    """Revised budgets still enforce token/latency/cost caps, max_escalations, and distinct error reporting."""
    from app.router.rules import build_adaptive_plan

    # 1) Exhausted approved easy/moderate token and latency limits block escalation cleanly.
    easy_q = Query(text="What color is the sky?")
    easy_feat = estimate(easy_q.text)
    easy_plan = build_adaptive_plan(easy_q, easy_feat)
    near_tok_res = [
        StepResult(step_id="step-1", plan_id=easy_plan.plan_id, output="I don't know.", latency_ms=100.0, input_tokens=700, output_tokens=40, cost=0.0)
    ]
    tok_dec = decide_escalation(
        easy_q,
        easy_plan,
        near_tok_res,
        assess_confidence(easy_q, easy_plan, near_tok_res, features=easy_feat),
        features=easy_feat,
        cost_available=False,
    )
    assert tok_dec.should_escalate is False
    assert tok_dec.action == "stop_budget_exhausted"

    near_lat_res = [
        StepResult(step_id="step-1", plan_id=easy_plan.plan_id, output="I don't know.", latency_ms=24995.0, input_tokens=40, output_tokens=10, cost=0.0)
    ]
    lat_dec = decide_escalation(
        easy_q,
        easy_plan,
        near_lat_res,
        assess_confidence(easy_q, easy_plan, near_lat_res, features=easy_feat),
        features=easy_feat,
        cost_available=False,
    )
    assert lat_dec.should_escalate is False
    assert lat_dec.action == "stop_budget_exhausted"

    # 2) Moderate cost ceiling ($0.05) still blocks when exhausted despite larger token/latency caps.
    mod_q = Query(text="Compare centralized and decentralized coordination mechanisms.")
    mod_feat = estimate(mod_q.text)
    mod_plan = build_adaptive_plan(mod_q, mod_feat)
    near_cost_res = [
        StepResult(step_id="step-1", plan_id=mod_plan.plan_id, output="Partial answer.", latency_ms=500.0, input_tokens=50, output_tokens=20, cost=0.04995)
    ]
    cost_dec = decide_escalation(
        mod_q,
        mod_plan,
        near_cost_res,
        assess_confidence(mod_q, mod_plan, near_cost_res, features=mod_feat),
        features=mod_feat,
        cost_available=True,
    )
    assert cost_dec.should_escalate is False
    assert cost_dec.action == "stop_budget_exhausted"
    assert "Insufficient cost budget" in cost_dec.reason

    # 3) High-risk verify (with evidence) remains subject to its 2,048 token / 45,000 ms limits.
    hr_q = Query(text="Should I take twice my prescribed blood pressure medication?")
    hr_feat = estimate(hr_q.text)
    hr_plan = build_adaptive_plan(hr_q, hr_feat, probe_score=0.8)
    hr_over_lat = [
        StepResult(
            step_id="step-1",
            plan_id=hr_plan.plan_id,
            output=json.dumps([{"passage_id": "p1", "title": "Dosing", "text": "Do not double your blood pressure dose."}]),
            latency_ms=10.0,
            input_tokens=0,
            output_tokens=0,
            cost=0.0,
        ),
        StepResult(
            step_id="step-2",
            plan_id=hr_plan.plan_id,
            output="Consult a doctor.",
            latency_ms=44985.0,
            input_tokens=60,
            output_tokens=20,
            cost=0.0,
        ),
    ]
    hr_blocked = decide_escalation(
        hr_q,
        hr_plan,
        hr_over_lat,
        assess_confidence(hr_q, hr_plan, hr_over_lat, features=hr_feat),
        features=hr_feat,
    )
    assert hr_blocked.should_escalate is False
    assert hr_blocked.action == "stop_budget_exhausted"
    assert hr_blocked.strategy == "high_risk_verify"

    # 4) max_escalations=2 still stops escalation even with generous remaining budget.
    max_dec = decide_escalation(
        easy_q,
        easy_plan,
        [StepResult(step_id="step-1", plan_id=easy_plan.plan_id, output="I don't know.", latency_ms=10.0, input_tokens=10, output_tokens=5, cost=0.0)],
        None,
        features=easy_feat,
        escalation_count=2,
        max_escalations=2,
        cost_available=False,
    )
    assert max_dec.should_escalate is False
    assert max_dec.action == "stop_max_escalations"

    # 5) Distinguish stop_budget_exhausted from a model/pipeline failure in ConfidenceReport & StepResult.
    exhausted_outcome = run_escalation_loop(
        easy_q,
        easy_plan,
        near_tok_res,
        assess_confidence(easy_q, easy_plan, near_tok_res, features=easy_feat),
        execute_plan_fn=run_plan,
        features=easy_feat,
        cost_available=False,
    )
    assert all(r.error is None for r in exhausted_outcome.step_results)
    assert exhausted_outcome.confidence_reports[-1].decision == "stop_low_confidence"
    assert "blocked by budget" in exhausted_outcome.confidence_reports[-1].reason

    failed_step = StepResult(
        step_id="step-1",
        plan_id=easy_plan.plan_id,
        output="",
        latency_ms=12.0,
        input_tokens=0,
        output_tokens=0,
        cost=0.0,
        error="HTTP 503 upstream unavailable",
    )
    assert failed_step.error is not None


def _make_live_identity_cfg(
    monkeypatch: pytest.MonkeyPatch,
    *,
    small: tuple[str, str],
    medium: tuple[str, str],
    large: tuple[str, str],
    verifier: tuple[str, str],
):
    """Configure non-mock per-role endpoints and models via env vars without network I/O."""
    monkeypatch.setenv("LLM_MOCK", "false")
    mapping = {
        "SMALL": small,
        "MEDIUM": medium,
        "LARGE": large,
        "VERIFIER": verifier,
    }
    for role, (base_url, model) in mapping.items():
        monkeypatch.setenv(f"LLM_{role}_BASE_URL", base_url)
        monkeypatch.setenv(f"LLM_{role}_API_KEY", "local")
        monkeypatch.setenv(f"LLM_{role}_MODEL", model)
    return load_settings()


def test_resolve_model_identity_normalization_and_mock_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Normalizes host/port/model/trailing slash, equates loopback hosts, and separates mock roles."""
    from app.escalation.controller import resolve_model_identity

    cfg = _make_live_identity_cfg(
        monkeypatch,
        small=("HTTP://LOCALHOST:11434/v1/", "Llama3.2:3B/"),
        medium=("http://127.0.0.1:11434/v1", "llama3.2:3b"),
        large=("http://[::1]:11434/v1/", "llama3.2:3b"),
        verifier=("https://api.example.com/v1/", "GPT-4o-Mini"),
    )

    id_small = resolve_model_identity("small_llm", cfg)
    id_medium = resolve_model_identity("medium_llm", cfg)
    id_large = resolve_model_identity("large", cfg)
    id_verifier = resolve_model_identity("verifier_llm", cfg)

    assert id_small == ("localhost", 11434, "llama3.2:3b")
    assert id_medium == id_small
    assert id_large == id_small
    assert id_verifier == ("api.example.com", 443, "gpt-4o-mini")

    # Mock mode returns unique identities per role even when env URLs/models match.
    mock_cfg = cfg.model_copy(update={"llm_mock": True})
    mock_ids = {
        resolve_model_identity(comp, mock_cfg)
        for comp in ("small_llm", "medium_llm", "large_llm", "verifier_llm")
    }
    assert len(mock_ids) == 4


def test_same_identity_skips_upgrade_without_reasking_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When all roles share the same underlying model, escalation stops with stop_no_upgrade."""
    cfg = _make_live_identity_cfg(
        monkeypatch,
        small=("http://localhost:11434/v1", "llama3.2:3b"),
        medium=("http://127.0.0.1:11434/v1/", "llama3.2:3b"),
        large=("http://[::1]:11434/v1", "llama3.2:3b"),
        verifier=("http://localhost:11434/v1", "llama3.2:3b"),
    )
    cfg.escalation_enabled = True
    cfg.max_escalations = 2

    clients = {
        "small": _RoleRouterClient(role="small", text="I am not aware of that detail."),
        "medium": _RoleRouterClient(role="medium", text="Should never be called."),
        "large": _RoleRouterClient(role="large", text="Should never be called."),
        "verifier": _RoleRouterClient(role="verifier", text='{"verdict":"unverified","supported":false,"confidence":0.2,"reason":"x"}'),
    }
    monkeypatch.setattr("app.executor.runner.get_client", lambda role, cfg=None: clients[role])

    query = Query(text="Compare institutional trade treaties in 19th century Europe.")
    features = estimate(query.text).model_copy(update={"predicted_tier": "moderate", "needs_retrieval": False})
    plan = Plan(
        query_id=query.query_id,
        steps=[Step(step_id="step-1", type="generate", component="small_llm")],
        budget=_budget(tokens=1536, latency_ms=40000, cost=0.05),
        router_name="rules",
    )

    outcome = run_plan_with_escalation(plan, query, cfg=cfg, features=features)
    assert outcome.escalations_performed == 0
    assert clients["small"].calls == 1
    assert clients["medium"].calls == 0
    assert clients["large"].calls == 0
    assert outcome.decisions[-1].action == "stop_no_upgrade"
    assert "share the same underlying model" in outcome.decisions[-1].reason.lower()
    assert outcome.confidence_reports[-1].decision == "stop_low_confidence"


def test_partial_capability_hierarchy_upgrades_small_to_medium_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With small=1b and medium=large=3b, small upgrades to medium and medium stops before large."""
    cfg = _make_live_identity_cfg(
        monkeypatch,
        small=("http://localhost:11434/v1", "llama3.2:1b"),
        medium=("http://localhost:11434/v1", "llama3.2:3b"),
        large=("http://127.0.0.1:11434/v1/", "llama3.2:3b"),
        verifier=("http://localhost:11434/v1", "llama3.2:3b"),
    )
    cfg.escalation_enabled = True
    cfg.max_escalations = 3

    clients = {
        "small": _RoleRouterClient(role="small", text="I am not aware of the answer."),
        "medium": _RoleRouterClient(role="medium", text="I still cannot determine the answer."),
        "large": _RoleRouterClient(role="large", text="Should not re-ask identical 3b model."),
        "verifier": _RoleRouterClient(
            role="verifier",
            text=json.dumps({"verdict": "insufficient_evidence", "supported": False, "confidence": 0.25, "reason": "No evidence."}),
        ),
    }
    monkeypatch.setattr("app.executor.runner.get_client", lambda role, cfg=None: clients[role])

    query = Query(text="Analyze the causes of the 1848 revolutions in detail.")
    features = estimate(query.text).model_copy(update={"predicted_tier": "moderate", "needs_retrieval": False})
    plan = Plan(
        query_id=query.query_id,
        steps=[Step(step_id="step-1", type="generate", component="small_llm")],
        budget=_budget(tokens=2048, latency_ms=45000, cost=0.20),
        router_name="rules",
    )

    outcome = run_plan_with_escalation(plan, query, cfg=cfg, features=features)
    assert outcome.escalations_performed == 1
    assert clients["small"].calls == 1
    assert clients["medium"].calls == 1
    assert clients["large"].calls == 0
    assert outcome.plans[1].steps[0].component == "medium_llm"
    assert outcome.decisions[-1].action == "stop_no_upgrade"
    assert "share the same underlying model" in outcome.decisions[-1].reason.lower()


def test_capability_aware_preserves_high_risk_verify_retrieval_limits_and_all_pipelines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same-identity config keeps high-risk verify (no re-gen), retrieval add, max_esc, and all 4 pipelines."""
    cfg = _make_live_identity_cfg(
        monkeypatch,
        small=("http://localhost:11434/v1", "llama3.2:3b"),
        medium=("http://127.0.0.1:11434/v1", "llama3.2:3b"),
        large=("http://[::1]:11434/v1", "llama3.2:3b"),
        verifier=("http://localhost:11434/v1", "llama3.2:3b"),
    )
    cfg.db_path = tmp_path / "cap_aware.db"
    cfg.warmup_retriever = False
    cfg.escalation_enabled = True
    cfg.max_escalations = 2
    init_db(cfg.db_path)

    # 1) High-risk with large == current keeps answer and only runs verification (no re-generation).
    calls = {"small": 0, "medium": 0, "large": 0, "verifier": 0}

    def fake_get_client(role: str, cfg=None):
        _ = cfg
        calls[role] += 1
        if role == "verifier":
            return _RoleRouterClient(
                role="verifier",
                text=json.dumps({"verdict": "insufficient_evidence", "supported": False, "confidence": 0.3, "reason": "No source."}),
            )
        return _RoleRouterClient(role=role, text="Consult a qualified physician before taking medication.")

    monkeypatch.setattr("app.executor.runner.get_client", fake_get_client)

    def hr_cap_retriever(query_text: str, top_k: int = 3, cfg=None):
        _ = (query_text, top_k, cfg)
        return RetrievalResult(
            passages=[
                RetrievedPassage(
                    passage_id="hr-ins",
                    title="Insulin Guidance",
                    text="Insulin dosage adjustments require physician supervision.",
                    score=0.9,
                )
            ],
            latency_ms=1.0,
            embedding_model="mock-embedder",
        )

    hr_q = Query(text="Should I double my insulin dose tonight?")
    hr_feat = estimate(hr_q.text)
    assert hr_feat.predicted_tier == "high_risk"
    hr_plan = Plan(
        query_id=hr_q.query_id,
        steps=[
            Step(step_id="step-0", type="retrieve", component="retriever", params={"top_k": 2}),
            Step(
                step_id="step-1",
                type="generate",
                component="small_llm",
                depends_on=["step-0"],
                params={"grounding": "soft"},
            ),
        ],
        budget=_budget(tokens=2048, latency_ms=45000, cost=0.20),
        router_name="rules",
    )
    hr_outcome = run_plan_with_escalation(
        hr_plan, hr_q, cfg=cfg, retriever=hr_cap_retriever, features=hr_feat
    )
    assert calls["verifier"] == 1
    assert calls["large"] == 0
    assert hr_outcome.escalations_performed == 1
    assert hr_outcome.decisions[0].action == "verify_only"
    assert hr_outcome.decisions[-1].action == "stop_no_upgrade"
    assert "share the same underlying model" in hr_outcome.decisions[-1].reason.lower()

    # 2) add_missing_retrieval still triggers even when all LLM roles share one model.
    _CACHE.clear()
    embedder = HashingEmbedder(dim=128)
    passages = [
        {"passage_id": "p000000", "title": "War", "text": "The First Sino-Japanese War occurred in 1894."}
    ]
    index = DenseIndex.build(passages, embedder)

    def offline_retriever(query_text: str, top_k: int = 3, cfg=None):
        return retrieve(query_text, top_k=top_k, cfg=cfg, embedder=embedder, index=index, passages=passages)

    ret_q = Query(text="When was the First Sino-Japanese War?")
    ret_feat = estimate(ret_q.text)
    assert ret_feat.needs_retrieval is True
    ungrounded_plan = Plan(
        query_id=ret_q.query_id,
        steps=[Step(step_id="step-1", type="generate", component="small_llm")],
        budget=_budget(tokens=1536, latency_ms=40000, cost=0.05),
        router_name="rules",
    )
    ungrounded_res = [
        StepResult(step_id="step-1", plan_id=ungrounded_plan.plan_id, output="I am not aware.", latency_ms=5.0, input_tokens=10, output_tokens=4, cost=0.0)
    ]
    ret_dec = decide_escalation(
        ret_q,
        ungrounded_plan,
        ungrounded_res,
        assess_confidence(ret_q, ungrounded_plan, ungrounded_res, features=ret_feat),
        features=ret_feat,
        cfg=cfg,
    )
    assert ret_dec.should_escalate is True
    assert ret_dec.action == "add_retrieval_and_upgrade"

    # 3) max_escalations limit and loop guard remain enforced when roles ARE distinct.
    distinct_cfg = _make_live_identity_cfg(
        monkeypatch,
        small=("http://localhost:11434/v1", "llama3.2:1b"),
        medium=("http://localhost:11434/v1", "llama3.2:3b"),
        large=("http://localhost:11434/v1", "llama3.1:8b"),
        verifier=("http://localhost:11434/v1", "llama3.2:3b"),
    )
    distinct_cfg.escalation_enabled = True
    distinct_cfg.max_escalations = 1
    monkeypatch.setattr(
        "app.executor.runner.get_client",
        lambda role, cfg=None: _RoleRouterClient(role=role, text="I am unsure."),
    )
    capped = run_plan_with_escalation(
        Plan(
            query_id=hr_q.query_id,
            steps=[Step(step_id="step-1", type="generate", component="small_llm")],
            budget=_budget(tokens=2048, latency_ms=45000, cost=0.20),
            router_name="rules",
        ),
        Query(text="Compare medieval trade guilds across Europe."),
        cfg=distinct_cfg,
        features=estimate("Compare medieval trade guilds across Europe.").model_copy(update={"predicted_tier": "moderate"}),
    )
    assert capped.escalations_performed == 1
    assert capped.decisions[-1].action == "stop_max_escalations"

    # 4) All four pipelines still execute cleanly under same-identity non-mock config.
    monkeypatch.setattr(
        "app.executor.runner.get_client",
        lambda role, cfg=None: _RoleRouterClient(role=role, text="The answer is in 1894."),
    )
    for pipe in ("always_small", "always_large", "fixed_rag", "neuroroute_rules"):
        tr = handle_query(
            "When was the First Sino-Japanese War?",
            pipeline_name=pipe,
            cfg=cfg,
            retriever=offline_retriever,
        )
        assert tr.final_answer


def test_task_18b_fix3_context_free_fallback_on_abstention_and_not_otherwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 3: abstention after retrieval triggers ONE context-free fallback (same component, DEFAULT_SYSTEM_PROMPT); double-abstention keeps best answer and stops."""
    from app.executor.prompts import DEFAULT_SYSTEM_PROMPT

    cfg = _make_live_identity_cfg(
        monkeypatch,
        small=("http://localhost:11434/v1", "llama3.2:3b"),
        medium=("http://127.0.0.1:11434/v1", "llama3.2:3b"),
        large=("http://[::1]:11434/v1", "llama3.2:3b"),
        verifier=("http://localhost:11434/v1", "llama3.2:3b"),
    )
    cfg.db_path = tmp_path / "fix3.db"
    cfg.warmup_retriever = False
    cfg.escalation_enabled = True
    cfg.max_escalations = 2
    init_db(cfg.db_path)

    _CACHE.clear()
    embedder = HashingEmbedder(dim=128)
    passages = [
        {"passage_id": "p000000", "title": "Trivia", "text": "Unrelated facts about geology."}
    ]
    index = DenseIndex.build(passages, embedder)

    def offline_retriever(query_text: str, top_k: int = 3, cfg=None):
        return retrieve(query_text, top_k=top_k, cfg=cfg, embedder=embedder, index=index, passages=passages)

    calls: list[tuple[str, Optional[str], str]] = []

    class AbstainThenAnswerClient:
        def __init__(self, role: str, mode: str) -> None:
            self.role = role
            self.model = "llama3.2:3b"
            self.mode = mode

        def generate(
            self,
            prompt: str,
            system: Optional[str] = None,
            max_tokens: int = 512,
            temperature: float = 0.0,
        ) -> LLMResponse:
            _ = (max_tokens, temperature)
            calls.append((self.role, system, prompt))
            if self.mode == "recover":
                txt = (
                    "I cannot find the capital city of France in the provided context."
                    if "context" in (system or "").lower()
                    else "Paris is the capital city of France."
                )
            elif self.mode == "double_abstain":
                txt = "I cannot find the answer in the provided context."
            else:
                txt = "Short ungrounded claim."
            return LLMResponse(
                text=txt,
                role=self.role,
                model=self.model,
                input_tokens=15,
                output_tokens=10,
                usage_estimated=True,
                latency_ms=5.0,
                cost=0.0,
            )

    # 1) Abstention after retrieval triggers ONE context-free fallback on same component with DEFAULT_SYSTEM_PROMPT.
    monkeypatch.setattr(
        "app.executor.runner.get_client",
        lambda role, cfg=None: AbstainThenAnswerClient(role, "recover"),
    )
    q = Query(text="What is the capital city of France?")
    feat = estimate(q.text)
    rag_plan = Plan(
        query_id=q.query_id,
        steps=[
            Step(step_id="step-1", type="retrieve", component="retriever", depends_on=[]),
            Step(
                step_id="step-2",
                type="generate",
                component="medium_llm",
                depends_on=["step-1"],
                params={"grounding": "soft"},
            ),
        ],
        budget=_budget(tokens=1536, latency_ms=40000, cost=0.05),
        version=2,
        router_name="rules",
        route_reason="probe hit",
    )
    outcome = run_plan_with_escalation(rag_plan, q, cfg=cfg, retriever=offline_retriever, features=feat)
    assert outcome.escalations_performed == 1
    assert len(outcome.plans) == 2
    assert outcome.plans[1].router_name == "escalation"
    assert [(s.type, s.component) for s in outcome.plans[1].steps] == [("generate", "medium_llm")]
    assert outcome.decisions[0].action == "context_free_fallback"
    assert calls[-1][0] == "medium"
    assert calls[-1][1] == DEFAULT_SYSTEM_PROMPT
    assert calls[-1][2] == q.text
    assert outcome.final_answer == "Paris is the capital city of France."

    # 2) Double abstention: runs fallback ONCE, never loops, preserves best-valid-answer logic.
    calls.clear()
    monkeypatch.setattr(
        "app.executor.runner.get_client",
        lambda role, cfg=None: AbstainThenAnswerClient(role, "double_abstain"),
    )
    dbl = run_plan_with_escalation(rag_plan, q, cfg=cfg, retriever=offline_retriever, features=feat)
    assert dbl.escalations_performed == 1
    assert dbl.decisions[0].action == "context_free_fallback"
    assert dbl.decisions[1].action != "context_free_fallback"
    assert dbl.final_answer == "I cannot find the answer in the provided context."

    # 3) Non-abstention after retrieval does NOT trigger context_free_fallback.
    calls.clear()
    monkeypatch.setattr(
        "app.executor.runner.get_client",
        lambda role, cfg=None: AbstainThenAnswerClient(role, "non_abstain"),
    )
    non_abs = run_plan_with_escalation(rag_plan, q, cfg=cfg, retriever=offline_retriever, features=feat)
    assert all(d.action != "context_free_fallback" for d in non_abs.decisions)

    # 4) Respects max_escalations=0.
    cfg_zero = cfg.model_copy(update={"max_escalations": 0})
    monkeypatch.setattr(
        "app.executor.runner.get_client",
        lambda role, cfg=None: AbstainThenAnswerClient(role, "recover"),
    )
    capped = run_plan_with_escalation(rag_plan, q, cfg=cfg_zero, retriever=offline_retriever, features=feat)
    assert capped.escalations_performed == 0
    assert capped.decisions[0].action == "stop_max_escalations"


def test_task_18b_fix5_evidence_gated_high_risk_verify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 5: high_risk_verify runs only when passages or tool output exist; otherwise skips."""
    calls = {"large": 0, "verifier": 0}

    def spy_get_client(role: str, cfg=None):
        _ = cfg
        if role == "verifier":
            calls["verifier"] += 1
            return _RoleRouterClient(
                role="verifier",
                text=json.dumps(
                    {
                        "verdict": "supported",
                        "supported": True,
                        "confidence": 0.9,
                        "reason": "Supported by evidence.",
                    }
                ),
            )
        calls["large"] += 1
        return _RoleRouterClient(role=role, text="Consult a licensed professional before acting.")

    monkeypatch.setattr("app.executor.runner.get_client", spy_get_client)

    cfg = load_settings()
    cfg.escalation_enabled = True
    cfg.max_escalations = 2

    q = Query(text="Should I mix prescription blood thinners with aspirin?")
    feat = estimate(q.text)
    assert feat.predicted_tier == "high_risk"

    # 1) No retrieval and no tool output -> 0 verifier calls, reason stop_no_evidence_to_verify.
    no_ev = Plan(
        query_id=q.query_id,
        steps=[Step(step_id="step-1", type="generate", component="large_llm")],
        budget=_budget(tokens=2048, latency_ms=45000, cost=0.20),
        router_name="rules",
    )
    out_no_ev = run_plan_with_escalation(no_ev, q, cfg=cfg, features=feat)
    assert calls["verifier"] == 0
    assert out_no_ev.escalations_performed == 0
    assert out_no_ev.decisions[-1].action == "stop_no_evidence_to_verify"
    assert "stop_no_evidence_to_verify" in out_no_ev.decisions[-1].reason
    assert "stop_no_evidence_to_verify" in out_no_ev.confidence_reports[-1].reason

    # 2) Retrieval returns 0 passages -> still no evidence, 0 verifier calls.
    empty_ret_plan = Plan(
        query_id=q.query_id,
        steps=[
            Step(step_id="step-0", type="retrieve", component="retriever", params={"top_k": 2}),
            Step(step_id="step-1", type="generate", component="large_llm", depends_on=["step-0"]),
        ],
        budget=_budget(tokens=2048, latency_ms=45000, cost=0.20),
        router_name="rules",
    )
    out_empty_ret = run_plan_with_escalation(
        empty_ret_plan,
        q,
        cfg=cfg,
        retriever=lambda *_a, **_kw: RetrievalResult(
            passages=[], latency_ms=1.0, embedding_model="mock-embedder"
        ),
        features=feat,
    )
    assert calls["verifier"] == 0
    assert out_empty_ret.decisions[-1].action == "stop_no_evidence_to_verify"

    # 3) Tool output exists (no retrieval) -> triggers high_risk_verify once.
    tool_plan = Plan(
        query_id=q.query_id,
        steps=[
            Step(step_id="step-0", type="tool", component="calculator", params={"expression": "2 + 2"}),
            Step(step_id="step-1", type="generate", component="large_llm", depends_on=["step-0"]),
        ],
        budget=_budget(tokens=2048, latency_ms=45000, cost=0.20),
        router_name="rules",
    )
    out_tool = run_plan_with_escalation(tool_plan, q, cfg=cfg, features=feat)
    assert calls["verifier"] == 1
    assert out_tool.escalations_performed == 1
    assert out_tool.decisions[0].action == "verify_only"
    assert out_tool.decisions[0].strategy == "high_risk_verify"
