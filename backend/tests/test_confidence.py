"""Offline unit tests for heuristic confidence assessment and executor integration."""

import json
from pathlib import Path
from typing import Optional

import pytest

from app.confidence.checker import (
    _looks_incomplete_or_abstention,
    assess_confidence,
    evaluate_threshold_decision,
    select_confidence_threshold,
)
from app.confidence.constants import (
    ABSTENTION_CAP,
    DEFAULT_CONFIDENCE_THRESHOLD,
    NO_EVIDENCE_CAP,
    TIER_CONFIDENCE_THRESHOLDS,
    UNVERIFIED_RETRIEVAL_CAP,
)
from app.confidence.verifier import VerificationResult
from app.config import load_settings
from app.escalation.controller import decide_escalation
from app.estimator.features import estimate
from app.executor.runner import run_plan_with_confidence
from app.gateway.service import handle_query
from app.llm.base import LLMResponse
from app.schemas import (
    Budget,
    ConfidenceReport,
    Features,
    Plan,
    Query,
    RetrievalResult,
    RetrievedPassage,
    Step,
    StepResult,
)
from app.telemetry.db import init_db


def _budget() -> Budget:
    return Budget(max_tokens=1024, max_latency_ms=10000, max_cost=0.10)


def test_confidence_successful_tool_backed_execution() -> None:
    """Tool success with grounded output produces high confidence and valid report."""
    query = Query(text="What is 15% of 240?")
    features = estimate(query.text)
    plan = Plan(
        query_id=query.query_id,
        steps=[
            Step(step_id="step-1", type="tool", component="calculator", depends_on=[]),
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
            output="15% of 240 is 36.",
            latency_ms=5.0,
            input_tokens=12,
            output_tokens=6,
            cost=0.0,
        ),
    ]

    report = assess_confidence(query, plan, results, features=features)
    assert isinstance(report, ConfidenceReport)
    assert 0.7 <= report.score <= 0.90
    assert report.decision == "return"
    assert report.signals["execution_ok"] == 1.0
    assert report.signals["tool_ok"] == 1.0
    assert report.signals["tool_number_grounded"] == 1.0
    assert "calculator tool output" in report.reason.lower()


def test_confidence_empty_answer_is_zero() -> None:
    """Empty or whitespace-only answer produces zero confidence and escalate decision."""
    query = Query(text="Explain tides.")
    plan = Plan(
        query_id=query.query_id,
        steps=[Step(step_id="step-1", type="generate", component="small_llm", depends_on=[])],
        budget=_budget(),
        router_name="always_small",
    )
    results = [
        StepResult(
            step_id="step-1",
            plan_id=plan.plan_id,
            output="   ",
            latency_ms=2.0,
            input_tokens=5,
            output_tokens=0,
            cost=0.0,
        )
    ]

    report = assess_confidence(query, plan, results)
    assert report.score == 0.0
    assert report.signals["answer_present"] == 0.0
    assert report.decision == "escalate"
    assert "empty" in report.reason.lower()


def test_confidence_when_tool_step_fails() -> None:
    """Failed calculator/tool step drops confidence low even if downstream dependency skipped."""
    query = Query(text="Compute 1 / 0")
    plan = Plan(
        query_id=query.query_id,
        steps=[
            Step(step_id="step-1", type="tool", component="calculator", depends_on=[]),
            Step(step_id="step-2", type="generate", component="small_llm", depends_on=["step-1"]),
        ],
        budget=_budget(),
        router_name="rules",
    )
    results = [
        StepResult(
            step_id="step-1",
            plan_id=plan.plan_id,
            output="",
            latency_ms=0.2,
            input_tokens=0,
            output_tokens=0,
            cost=0.0,
            error="division by zero",
        ),
        StepResult(
            step_id="step-2",
            plan_id=plan.plan_id,
            output="",
            latency_ms=0.0,
            input_tokens=0,
            output_tokens=0,
            cost=0.0,
            error="dependency step-1 failed",
        ),
    ]

    report = assess_confidence(query, plan, results)
    assert report.score == 0.0
    assert report.signals["tool_used"] == 1.0
    assert report.signals["tool_ok"] == 0.0
    assert report.signals["execution_ok"] == 0.0
    assert "tool step failed" in report.reason.lower()
    assert report.decision == "escalate"


def test_confidence_with_retrieval_evidence_vs_missing_evidence() -> None:
    """Grounded retrieval scores higher than ungrounded or missing retrieval passages."""
    query = Query(text="Who invented the alternating current induction motor?")
    plan = Plan(
        query_id=query.query_id,
        steps=[
            Step(step_id="step-1", type="retrieve", component="retriever", depends_on=[]),
            Step(step_id="step-2", type="generate", component="medium_llm", depends_on=["step-1"]),
        ],
        budget=_budget(),
        router_name="fixed_rag",
    )
    passages_json = json.dumps(
        [
            {
                "passage_id": "p1",
                "title": "Nikola Tesla",
                "text": "Nikola Tesla invented the alternating current induction motor.",
                "score": 0.88,
            }
        ]
    )
    results_grounded = [
        StepResult(
            step_id="step-1",
            plan_id=plan.plan_id,
            output=passages_json,
            latency_ms=4.0,
            input_tokens=0,
            output_tokens=0,
            cost=0.0,
        ),
        StepResult(
            step_id="step-2",
            plan_id=plan.plan_id,
            output="Nikola Tesla invented the alternating current induction motor.",
            latency_ms=10.0,
            input_tokens=20,
            output_tokens=9,
            cost=0.0,
        ),
    ]
    report_grounded = assess_confidence(query, plan, results_grounded)

    # Same high similarity, but unrelated answer with zero overlap -> lower score!
    results_unaligned = [
        results_grounded[0],
        results_grounded[1].model_copy(update={"output": "Blueberries grow on shrubs."}),
    ]
    report_unaligned = assess_confidence(query, plan, results_unaligned)

    # Empty retrieval passages -> missing retrieval evidence penalty.
    results_missing = [
        results_grounded[0].model_copy(update={"output": "[]"}),
        results_grounded[1],
    ]
    report_missing = assess_confidence(query, plan, results_missing)

    assert report_grounded.signals["retrieval_used"] == 1.0
    assert report_grounded.signals["retrieval_overlap"] > 0.7
    assert report_grounded.score <= UNVERIFIED_RETRIEVAL_CAP
    assert report_grounded.score > report_unaligned.score
    assert report_missing.signals["retrieval_used"] == 0.0
    assert report_missing.score <= 0.35
    assert "no passages" in report_missing.reason.lower()


def test_confidence_plain_llm_not_treated_as_proof_and_schema_compatible() -> None:
    """Successful plain generation without evidence is capped strictly below proof."""
    query = Query(text="Should I take aspirin with ibuprofen?")
    features = estimate(query.text)
    assert features.predicted_tier == "high_risk"

    plan = Plan(
        query_id=query.query_id,
        steps=[Step(step_id="step-1", type="generate", component="large_llm", depends_on=[])],
        budget=_budget(),
        router_name="rules",
    )
    results = [
        StepResult(
            step_id="step-1",
            plan_id=plan.plan_id,
            output="You should consult a licensed doctor or pharmacist before mixing medications.",
            latency_ms=20.0,
            input_tokens=15,
            output_tokens=14,
            cost=0.0,
        )
    ]

    report = assess_confidence(query, plan, results, features=features)
    assert report.score <= NO_EVIDENCE_CAP
    assert report.score < TIER_CONFIDENCE_THRESHOLDS["high_risk"]
    assert report.signals["evidence_available"] == 0.0
    assert report.decision == "escalate"

    roundtrip = ConfidenceReport.model_validate_json(report.model_dump_json())
    assert roundtrip == report


def test_confidence_with_verifier_verdicts_and_executor_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifier outcomes adjust confidence cleanly; run_plan_with_confidence works offline."""
    monkeypatch.setattr("app.config.settings.llm_mock", True)
    query = Query(text="Name one primary color.")
    plan = Plan(
        query_id=query.query_id,
        steps=[Step(step_id="step-1", type="generate", component="small_llm", depends_on=[])],
        budget=_budget(),
        router_name="always_small",
    )

    step_results, report = run_plan_with_confidence(query=query, plan=plan)
    assert len(step_results) == 1
    assert 0.0 <= report.score <= DEFAULT_CONFIDENCE_THRESHOLD
    assert report.signals["execution_ok"] == 1.0

    # Contradicted verifier on large_llm stops with stop_low_confidence.
    large_plan = Plan(
        query_id=query.query_id,
        steps=[Step(step_id="step-1", type="generate", component="large_llm", depends_on=[])],
        budget=_budget(),
        router_name="rules",
    )
    large_results = [
        StepResult(
            step_id="step-1",
            plan_id=large_plan.plan_id,
            output="Green is the only primary color.",
            latency_ms=5.0,
            input_tokens=5,
            output_tokens=6,
            cost=0.0,
        )
    ]
    contradicted_vr = VerificationResult(
        status="completed",
        verdict="contradicted",
        supported=False,
        confidence=0.9,
        evidence_types=["retrieval"],
        reason="Passage lists red, blue, yellow.",
    )
    report_contra = assess_confidence(
        query, large_plan, large_results, verification=contradicted_vr
    )
    assert report_contra.score <= 0.15
    assert report_contra.decision == "stop_low_confidence"


@pytest.mark.parametrize(
    "answer",
    [
        "I couldn't find the answer.",
        "I couldn\u2019t find the answer in the passages.",
        "I could not find the answer.",
        "I can't find the answer.",
        "I cannot find the answer.",
        "I'm not aware of the answer.",
        "I don't have enough information.",
        "The answer isn't provided in the context.",
        "Cannot find it in the provided context.",
        "The provided context does not contain that detail.",
        "Not mentioned in the provided context.",
        "I don't know.",
        "Unable to answer.",
        "Insufficient information.",
    ],
)
def test_abstention_positive_contractions_and_legacy_phrases(answer: str) -> None:
    """Genuine abstentions including contractions, smart apostrophes, and legacy cues match."""
    assert _looks_incomplete_or_abstention(answer) is True


@pytest.mark.parametrize(
    "answer",
    [
        "Astronomers cannot find direct dark matter particles yet, though gravitational lensing shows its mass.",
        "Historians cannot answer every question about the Bronze Age collapse of 1200 BCE.",
        'The witness testified, "I cannot find the receipt," before the court ruled in favor of the tenant.',
        'The user manual notes an \u201cI don\'t know\u201d fallback option when fields are optional.',
        "Software forms display an 'insufficient information' prompt if an address line is blank.",
        "The study says researchers could not find surviving specimens prior to 1894.",
    ],
)
def test_abstention_negative_unrelated_prose_and_quoted_text(answer: str) -> None:
    """Third-person prose and quoted text mentioning refusal phrases do not false-positive."""
    assert _looks_incomplete_or_abstention(answer) is False


def test_abstention_partial_answers_and_truncation() -> None:
    """Partial answers admitting missing details or short truncated responses are flagged."""
    partial_hedge = (
        "I couldn't find the exact graduation year in the context, "
        "though the passage notes she taught at the university."
    )
    partial_soft = (
        "I'm not aware of a specific popular environmentalist from that passage. "
        "However, notable environmentalists include David Suzuki."
    )
    assert _looks_incomplete_or_abstention(partial_hedge) is True
    assert _looks_incomplete_or_abstention(partial_soft) is True
    assert _looks_incomplete_or_abstention("The war started in...") is True


def test_dg0007_abstention_regression_signals_low_confidence_and_escalation() -> None:
    """Regression: dg-0007 RAG refusal ('I couldn't find...') triggers ABSTENTION_CAP and escalation."""
    query = Query(text="What popular environmentalist is also a university alumni member?")
    features = estimate(query.text)
    assert features.predicted_tier == "easy"

    plan = Plan(
        query_id=query.query_id,
        steps=[
            Step(step_id="step-1", type="retrieve", component="retriever", depends_on=[]),
            Step(step_id="step-2", type="generate", component="medium_llm", depends_on=["step-1"]),
        ],
        budget=_budget(),
        version=2,
        router_name="rules",
    )
    passages_json = json.dumps(
        [
            {
                "passage_id": "p001541",
                "title": "University_of_Chicago",
                "text": "Other prominent alumni include anthropologists David Graeber and Donald Johanson.",
                "score": 0.4109,
            }
        ]
    )
    dg7_refusal = (
        "I couldn't find any information on a popular environmentalist being "
        "a university alumni member in the provided context."
    )
    results = [
        StepResult(
            step_id="step-1",
            plan_id=plan.plan_id,
            output=passages_json,
            latency_ms=35.0,
            input_tokens=0,
            output_tokens=0,
            cost=0.0,
        ),
        StepResult(
            step_id="step-2",
            plan_id=plan.plan_id,
            output=dg7_refusal,
            latency_ms=4723.0,
            input_tokens=508,
            output_tokens=22,
            cost=0.0,
        ),
    ]

    report = assess_confidence(query, plan, results, features=features)
    assert report.signals["answer_completeness"] == 0.25
    assert report.score <= ABSTENTION_CAP
    assert report.decision == "escalate"
    assert "abstention" in report.reason.lower()

    decision = decide_escalation(query, plan, results, report, features=features)
    assert decision.should_escalate is True
    assert decision.action == "context_free_fallback"
    assert decision.target_component == "medium_llm"
    assert decision.include_retrieval is False


def _synthetic_features(tier: str) -> Features:
    return Features(
        length_chars=65,
        length_words=9,
        has_numbers=False,
        has_math_operators=False,
        risk_score=0.8 if tier == "high_risk" else 0.0,
        difficulty_score=0.6 if tier == "moderate" else 0.05,
        needs_retrieval=False,
        needs_tool=False,
        needs_vision=False,
        predicted_tier=tier,  # type: ignore[arg-type]
    )


def test_threshold_selection_across_plan_types() -> None:
    """Threshold follows actual executed plan when promoted, while keeping easy/high_risk policy."""
    q = Query(text="Check threshold selection.")
    easy_feat = _synthetic_features("easy")
    mod_feat = _synthetic_features("moderate")
    hr_feat = _synthetic_features("high_risk")

    easy_plan = Plan(
        query_id=q.query_id,
        steps=[Step(step_id="step-1", type="generate", component="small_llm")],
        budget=_budget(),
        router_name="rules",
    )
    promoted_rag_plan = Plan(
        query_id=q.query_id,
        steps=[
            Step(step_id="step-1", type="retrieve", component="retriever"),
            Step(step_id="step-2", type="generate", component="medium_llm", depends_on=["step-1"]),
        ],
        budget=_budget(),
        version=2,
        router_name="rules",
    )
    escalated_large_plan = Plan(
        query_id=q.query_id,
        steps=[Step(step_id="esc-1", type="generate", component="large_llm")],
        budget=_budget(),
        version=3,
        router_name="escalation",
    )
    tool_plan = Plan(
        query_id=q.query_id,
        steps=[
            Step(step_id="step-1", type="tool", component="calculator"),
            Step(step_id="step-2", type="generate", component="small_llm", depends_on=["step-1"]),
        ],
        budget=_budget(),
        router_name="rules",
    )

    assert select_confidence_threshold(easy_plan, easy_feat) == (0.50, "easy")
    assert select_confidence_threshold(promoted_rag_plan, easy_feat) == (0.65, "moderate")
    assert select_confidence_threshold(escalated_large_plan, easy_feat) == (0.65, "moderate")
    assert select_confidence_threshold(tool_plan, easy_feat) == (0.65, "moderate")
    assert select_confidence_threshold(promoted_rag_plan, mod_feat) == (0.65, "moderate")
    assert select_confidence_threshold(easy_plan, hr_feat) == (0.75, "high_risk")
    assert select_confidence_threshold(promoted_rag_plan, hr_feat) == (0.75, "high_risk")
    assert select_confidence_threshold(easy_plan, None) == (0.65, "default")


def test_controlled_05194_escalates_on_promoted_medium_plan_but_returns_on_easy_plan() -> None:
    """Controlled score 0.5194 escalates at promoted 0.65 threshold and returns at easy 0.50."""
    q = Query(text="What popular environmentalist is also a university alumni member?")
    easy_feat = _synthetic_features("easy")

    easy_plan = Plan(
        query_id=q.query_id,
        steps=[Step(step_id="step-1", type="generate", component="small_llm")],
        budget=_budget(),
        router_name="rules",
    )
    promoted_medium_plan = Plan(
        query_id=q.query_id,
        steps=[
            Step(step_id="step-1", type="retrieve", component="retriever"),
            Step(step_id="step-2", type="generate", component="medium_llm", depends_on=["step-1"]),
        ],
        budget=_budget(),
        version=2,
        router_name="rules",
    )

    # At easy threshold 0.50, 0.5194 returns cleanly without escalating.
    dec_easy, thr_easy, tier_easy = evaluate_threshold_decision(
        0.5194, easy_plan, features=easy_feat
    )
    assert (dec_easy, thr_easy, tier_easy) == ("return", 0.50, "easy")

    easy_report = ConfidenceReport(
        score=0.5194,
        signals={"execution_ok": 1.0},
        decision=dec_easy,
        reason="Controlled score 0.5194 on easy plan.",
    )
    esc_easy = decide_escalation(
        q,
        easy_plan,
        [
            StepResult(
                step_id="step-1",
                plan_id=easy_plan.plan_id,
                output="Short answer.",
                latency_ms=5.0,
                input_tokens=8,
                output_tokens=2,
                cost=0.0005,
            )
        ],
        easy_report,
        features=easy_feat,
    )
    assert esc_easy.should_escalate is False

    # At promoted medium threshold 0.65, the exact same 0.5194 triggers escalation.
    dec_med, thr_med, tier_med = evaluate_threshold_decision(
        0.5194, promoted_medium_plan, features=easy_feat
    )
    assert (dec_med, thr_med, tier_med) == ("escalate", 0.65, "moderate")

    med_report = ConfidenceReport(
        score=0.5194,
        signals={"execution_ok": 1.0},
        decision=dec_med,
        reason="Controlled score 0.5194 on promoted medium_llm plan.",
    )
    esc_med = decide_escalation(
        q,
        promoted_medium_plan,
        [
            StepResult(
                step_id="step-1",
                plan_id=promoted_medium_plan.plan_id,
                output='[{"passage_id":"p1","title":"Chicago","text":"alumni passage","score":0.4109}]',
                latency_ms=5.0,
                input_tokens=0,
                output_tokens=0,
                cost=0.0,
            ),
            StepResult(
                step_id="step-2",
                plan_id=promoted_medium_plan.plan_id,
                output="Short answer.",
                latency_ms=5.0,
                input_tokens=8,
                output_tokens=2,
                cost=0.0005,
            ),
        ],
        med_report,
        features=easy_feat,
    )
    assert esc_med.should_escalate is True
    assert esc_med.action == "upgrade_model"
    assert esc_med.target_component == "large_llm"


def test_probe_promotion_end_to_end_follows_promoted_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Probe-hit promotion to medium_llm enforces 0.65 threshold and triggers escalation on 0.5194."""
    db_path = tmp_path / "probe_threshold.db"
    init_db(db_path)

    # Non-abstaining answer containing 2 content tokens out of 12 matching the passage
    # yields exact score 0.20 + 0.15 + 0.25*0.4109 + 0.40*(2/12) = 0.5194.
    canned_12_token_answer = (
        "university alumni background alpha beta gamma delta "
        "epsilon zeta eta theta iota"
    )
    passage_text = "Other prominent university alumni members studied physics here."

    class _FakeClient:
        def __init__(self, role: str) -> None:
            self.role = role

        def generate(
            self,
            prompt: str,
            system: Optional[str] = None,
            max_tokens: int = 512,
            temperature: float = 0.0,
        ) -> LLMResponse:
            _ = (prompt, system, max_tokens, temperature)
            if self.role == "verifier":
                return LLMResponse(
                    text=json.dumps(
                        {
                            "verdict": "supported",
                            "supported": True,
                            "confidence": 0.9,
                            "reason": "Supported.",
                        }
                    ),
                    role="verifier",
                    model="fake-verifier",
                    input_tokens=20,
                    output_tokens=15,
                    usage_estimated=True,
                    latency_ms=2.0,
                    cost=0.0001,
                    error=None,
                )
            return LLMResponse(
                text=canned_12_token_answer,
                role=self.role,
                model=f"fake-{self.role}",
                input_tokens=20,
                output_tokens=12,
                usage_estimated=True,
                latency_ms=4.0,
                cost=0.0002,
                error=None,
            )

    monkeypatch.setattr("app.executor.runner.get_client", lambda role, cfg=None: _FakeClient(role))

    def probe_hit_retriever(q_text: str, top_k: int = 3, cfg=None) -> RetrievalResult:
        _ = (q_text, cfg)
        return RetrievalResult(
            passages=[
                RetrievedPassage(
                    passage_id="p001",
                    title="Campus",
                    text=passage_text,
                    score=0.4109,
                )
            ][:top_k],
            latency_ms=3.0,
            embedding_model="fake-offline",
        )

    cfg = load_settings()
    cfg.db_path = db_path
    cfg.escalation_enabled = True
    cfg.max_escalations = 1

    trace = handle_query(
        "What popular environmentalist is also a university alumni member?",
        pipeline_name="neuroroute_rules",
        cfg=cfg,
        retriever=probe_hit_retriever,
    )

    assert trace.features is not None
    assert trace.features.predicted_tier == "easy"
    assert trace.confidence_reports[0].score == pytest.approx(0.5194)
    assert trace.confidence_reports[0].decision == "escalate"
    assert "0.65 (moderate)" in trace.confidence_reports[0].reason
    assert len(trace.plans) == 3  # rules_probe v1 -> rules v2 -> escalation v3
    assert trace.plans[2].router_name == "escalation"
