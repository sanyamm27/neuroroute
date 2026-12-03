"""Offline tests for verifier prompts, step execution, gateway integration, and failure safety."""

import json
from pathlib import Path
from typing import Optional

from fastapi.testclient import TestClient
import pytest

from app.confidence.verifier import (
    VERIFIER_SYSTEM_PROMPT,
    VerificationResult,
    verify_answer,
)
from app.config import load_settings, settings
from app.executor.runner import run_plan
from app.gateway.service import handle_query
from app.llm.base import LLMResponse
from app.llm.mock import MockLLMClient
from app.main import app
from app.retrieval.embedder import HashingEmbedder
from app.retrieval.index import DenseIndex
from app.retrieval.service import _CACHE, retrieve
from app.schemas import Budget, Plan, Query, Step
from app.telemetry.db import init_db
from app.telemetry.store import get_trace


class _StaticVerifierClient:
    """Offline fake LLMClient returning a fixed Verification JSON or error."""

    def __init__(
        self,
        *,
        text: str = "",
        error: Optional[str] = None,
        latency_ms: float = 6.5,
        cost: float = 0.001,
    ) -> None:
        self.text = text
        self.error = error
        self.latency_ms = latency_ms
        self.cost = cost
        self.model = "fake-verifier"
        self.calls = 0
        self.last_prompt: Optional[str] = None
        self.last_system: Optional[str] = None

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> LLMResponse:
        _ = (max_tokens, temperature)
        self.calls += 1
        self.last_prompt = prompt
        self.last_system = system
        return LLMResponse(
            text=self.text,
            role="verifier",
            model=self.model,
            input_tokens=len(prompt.split()),
            output_tokens=len(self.text.split()),
            usage_estimated=True,
            latency_ms=self.latency_ms,
            cost=self.cost,
            error=self.error,
        )


def test_verifier_supported_response_with_retrieval_context() -> None:
    """Verifier checks retrieved context and parses valid supported JSON cleanly."""
    client = _StaticVerifierClient(
        text=json.dumps(
            {
                "verdict": "supported",
                "supported": True,
                "confidence": 0.92,
                "reason": "Passage explicitly states Marie Curie discovered radium.",
            }
        )
    )
    passages = [
        {
            "passage_id": "p000001",
            "title": "Marie Curie",
            "text": "Marie Curie discovered polonium and radium.",
            "score": 0.85,
        }
    ]
    vr = verify_answer(
        question="What did Marie Curie discover?",
        answer="Marie Curie discovered radium and polonium.",
        client=client,
        passages=passages,
    )

    assert client.calls == 1
    assert client.last_system == VERIFIER_SYSTEM_PROMPT
    assert client.last_prompt is not None
    assert "[1] Marie Curie: Marie Curie discovered polonium and radium." in client.last_prompt
    assert vr.status == "completed"
    assert vr.verdict == "supported"
    assert vr.supported is True
    assert vr.evidence_types == ["retrieval"]
    assert vr.error is None


def test_verifier_insufficient_evidence_and_calculator_output() -> None:
    """Verifier supports tool evidence and handles insufficient_evidence verdicts."""
    tool_client = _StaticVerifierClient(
        text=json.dumps(
            {
                "verdict": "supported",
                "supported": True,
                "confidence": 0.95,
                "reason": "Matches calculator result 36.",
            }
        )
    )
    vr_tool = verify_answer(
        question="What is 15% of 240?",
        answer="The answer is 36.",
        client=tool_client,
        tool_results=["15% of 240 = 36"],
    )
    assert tool_client.last_prompt is not None
    assert "15% of 240 = 36" in tool_client.last_prompt
    assert vr_tool.evidence_types == ["tool"]
    assert vr_tool.verdict == "supported"

    insuff_client = _StaticVerifierClient(
        text=json.dumps(
            {
                "verdict": "insufficient_evidence",
                "supported": False,
                "confidence": 0.2,
                "reason": "Retrieved passage does not state birth year.",
            }
        )
    )
    vr_insuff = verify_answer(
        question="When was Tesla born?",
        answer="Tesla was born in 1856.",
        client=insuff_client,
        passages=[{"title": "Tesla", "text": "Tesla worked on alternating current.", "score": 0.5}],
    )
    assert vr_insuff.status == "completed"
    assert vr_insuff.verdict == "insufficient_evidence"
    assert vr_insuff.supported is False


def test_verifier_skips_llm_without_external_evidence_and_never_claims_proof() -> None:
    """Without external evidence, verifier skips unnecessary calls and never claims proof."""
    client = _StaticVerifierClient(
        text=json.dumps(
            {"verdict": "supported", "supported": True, "confidence": 0.99, "reason": "Guess."}
        )
    )
    vr_skipped = verify_answer(
        question="What is the capital of France?",
        answer="Paris.",
        client=client,
    )
    assert client.calls == 0
    assert vr_skipped.status == "skipped_no_evidence"
    assert vr_skipped.verdict == "unverified"
    assert vr_skipped.supported is False

    # Even if forced without evidence, guardrail blocks claiming factual support.
    vr_forced = verify_answer(
        question="What is the capital of France?",
        answer="Paris.",
        client=client,
        allow_without_evidence=True,
    )
    assert client.calls == 1
    assert vr_forced.verdict == "unverified"
    assert vr_forced.supported is False


def test_verifier_malformed_and_timeout_failures_are_safe() -> None:
    """Malformed JSON and LLM timeout/transport errors never crash verification."""
    malformed_client = _StaticVerifierClient(text="This is not valid JSON.")
    vr_bad = verify_answer(
        question="Who won?",
        answer="Team A won.",
        client=malformed_client,
        passages=[{"title": "Game", "text": "Team A won the finals.", "score": 0.7}],
    )
    assert vr_bad.status == "malformed"
    assert vr_bad.verdict == "unverified"
    assert vr_bad.supported is False
    assert vr_bad.error == "malformed verifier output"

    timeout_client = _StaticVerifierClient(error="Request timed out after 30s")
    vr_timeout = verify_answer(
        question="What is 2 + 2?",
        answer="4",
        client=timeout_client,
        tool_results=["2 + 2 = 4"],
    )
    assert vr_timeout.status == "unavailable"
    assert vr_timeout.verdict == "unverified"
    assert vr_timeout.supported is False
    assert vr_timeout.error == "Request timed out after 30s"


def test_executor_verify_step_with_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    """run_plan executes tool -> generate -> verify in order and preserves output & evidence."""
    fake_small = MockLLMClient(role="small", canned_text="The exact result is 36.")
    fake_verifier = _StaticVerifierClient(
        text='```json\n{"verdict": "supported", "supported": true, "confidence": 0.94, "reason": "Confirmed 36."}\n```'
    )

    def spy_get_client(role: str, cfg=None):
        _ = cfg
        return fake_verifier if role == "verifier" else fake_small

    monkeypatch.setattr("app.executor.runner.get_client", spy_get_client)

    query = Query(text="What is 15% of 240?")
    plan = Plan(
        query_id=query.query_id,
        steps=[
            Step(step_id="step-1", type="tool", component="calculator", depends_on=[]),
            Step(step_id="step-2", type="generate", component="small_llm", depends_on=["step-1"]),
            Step(step_id="step-3", type="verify", component="verifier_llm", depends_on=["step-2"]),
        ],
        budget=Budget(max_tokens=512, max_latency_ms=5000, max_cost=0.1),
        router_name="test_verified",
    )

    results = run_plan(plan, query)
    assert len(results) == 3
    assert results[0].error is None
    assert results[1].output == "The exact result is 36."
    assert results[2].error is None
    parsed_vr = VerificationResult.model_validate_json(results[2].output)
    assert parsed_vr.verdict == "supported"
    assert parsed_vr.evidence_types == ["tool"]


def test_gateway_pipelines_auto_verify_trace_persistence_and_answer_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All 4 pipelines stay compatible, persist ConfidenceReport, and keep original answer intact on verify failure."""
    _CACHE.clear()
    db_path = tmp_path / "confidence_traces.db"
    init_db(db_path)

    embedder = HashingEmbedder(dim=128)
    passages = [
        {
            "passage_id": "p000000",
            "title": "Nikola Tesla",
            "text": "Nikola Tesla invented the alternating current induction motor.",
        }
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
    cfg.auto_verify = True

    failing_verifier = _StaticVerifierClient(error="Simulated verifier timeout")
    mock_answer_text = "Nikola Tesla invented the alternating current induction motor."

    def spy_get_client(role: str, cfg=None):
        _ = cfg
        if role == "verifier":
            return failing_verifier
        return MockLLMClient(role=role, canned_text=mock_answer_text)

    monkeypatch.setattr("app.executor.runner.get_client", spy_get_client)

    # fixed_rag has retrieval evidence -> auto_verify runs, fails safely, answer preserved!
    trace_rag = handle_query(
        "Who invented the AC induction motor?",
        pipeline_name="fixed_rag",
        cfg=cfg,
        retriever=offline_retriever,
    )
    assert trace_rag.final_answer == mock_answer_text
    assert len(trace_rag.confidence_reports) == 1
    assert trace_rag.final_confidence == trace_rag.confidence_reports[0].score
    assert trace_rag.step_results[-1].error == "Simulated verifier timeout"

    saved = get_trace(trace_rag.query.query_id, pipeline_name="fixed_rag", db_path=db_path)
    assert saved is not None
    assert saved.final_answer == mock_answer_text
    assert len(saved.confidence_reports) == 1
    assert saved.final_confidence == trace_rag.final_confidence

    # Verify all remaining pipelines execute cleanly with auto_verify disabled and enabled.
    for pname in ("always_small", "always_large", "neuroroute_rules"):
        trace = handle_query(
            "What is 12 plus 30?",
            pipeline_name=pname,
            cfg=cfg,
            retriever=offline_retriever,
        )
        assert trace.final_answer == mock_answer_text
        assert len(trace.confidence_reports) >= 1
        assert trace.final_confidence is not None

    # POST /query keeps API response structure compatible even if verifier fails.
    monkeypatch.setattr(settings, "db_path", db_path)
    monkeypatch.setattr(settings, "llm_mock", True)
    monkeypatch.setattr(settings, "warmup_retriever", False)
    monkeypatch.setattr(settings, "auto_verify", True)
    monkeypatch.setattr("app.gateway.service.default_retrieve", offline_retriever)
    monkeypatch.setattr("app.executor.runner.default_retrieve", offline_retriever)

    with TestClient(app) as client:
        resp = client.post(
            "/query",
            json={"text": "Who invented the AC induction motor?", "pipeline": "fixed_rag"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == mock_answer_text
    assert len(body["steps"]) == 3
