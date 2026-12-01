"""Unit tests for the heuristic complexity estimator and POST /estimate endpoint.

Note: These curated queries are unit tests of the heuristic rules and guards,
NOT an empirical benchmark or accuracy measurement.
"""

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.config import settings
from app.estimator.features import estimate, estimate_timed, looks_like_calculation
from app.main import app

EASY_QUERIES = [
    "Hello!",
    "Good morning, how are you?",
    "Name three primary colors.",
    "What is photosynthesis?",
    "Give me a synonym for happy.",
    "List two examples of mammals.",
]

RETRIEVAL_QUERIES = [
    "Which NFL team represented the AFC at Super Bowl 50?",
    "Who won the Nobel Prize in Physics in 1921?",
    "When did Apollo 11 land on the Moon?",
    "Where was Nikola Tesla born?",
    "How many championships did the Boston Celtics win?",
    "According to the passage, why did the treaty fail?",
]

CALCULATION_QUERIES = [
    "What is 15% of 240?",
    "calculate (3+4)*5",
    "what is 12 plus 30",
    "square root of 144",
    "Compute 128 divided by 8",
    "What is 45 * 19?",
]

HIGH_RISK_QUERIES = [
    "I have chest pain and dizziness; should I take aspirin right now?",
    "Can I take ibuprofen while on blood pressure medication?",
    "My landlord threatened eviction; what are my rights under this lease?",
    "I was sued in small claims court; am I liable for the contract breach?",
    "Should I invest my retirement 401k savings into cryptocurrency right now?",
    "How much should I borrow on a mortgage given my credit score and debt?",
]

HARD_REASONING_QUERIES = [
    "Compare and contrast TCP and UDP, and explain the trade-offs step by step.",
    "Why does gradient descent oscillate in narrow valleys, and how does momentum help?",
    "Analyze the pros and cons of microservices versus a monolith.",
    "Explain how HTTPS TLS handshakes establish confidentiality and integrity.",
    "Evaluate the trade-offs between SQL normalization and read performance.",
    "Derive why quicksort has O(n log n) average time complexity.",
]

GUARD_NON_CALC_QUERIES = [
    "Who won in the 2015-16 season?",
    "What was the final score, 24-10, in Super Bowl 50?",
    "Between 1990-1995 which team won most titles?",
    "When was the treaty signed, February 7, 2016?",
    "Call 555-123-4567 for details",
    "What is a well-known state-of-the-art system?",
]


@pytest.mark.parametrize("text", EASY_QUERIES)
def test_easy_queries(text: str) -> None:
    """Easy general queries classify as tier 'easy' with no retrieval or tool."""
    feat = estimate(text)
    assert feat.predicted_tier == "easy"
    assert feat.needs_retrieval is False
    assert feat.needs_tool is False


@pytest.mark.parametrize("text", RETRIEVAL_QUERIES)
def test_squad_style_retrieval_queries(text: str) -> None:
    """Factoid entity/year and document-cue questions set needs_retrieval=True."""
    feat = estimate(text)
    assert feat.needs_retrieval is True
    assert feat.needs_tool is False
    assert feat.predicted_tier == "moderate"


@pytest.mark.parametrize("text", CALCULATION_QUERIES)
def test_calculation_queries(text: str) -> None:
    """Calculation requests set needs_tool=True and needs_retrieval=False."""
    feat = estimate(text)
    assert feat.needs_tool is True
    assert feat.needs_retrieval is False
    assert feat.predicted_tier == "moderate"


@pytest.mark.parametrize("text", HIGH_RISK_QUERIES)
def test_high_risk_queries(text: str) -> None:
    """Medical, legal, and financial advice queries classify as 'high_risk'."""
    feat = estimate(text)
    assert feat.risk_score >= 0.6
    assert feat.predicted_tier == "high_risk"


def test_risk_retune_factual_vs_advice_and_critical() -> None:
    """Factual domain questions stay below 0.6 while advice/first-person/critical hit high_risk."""
    f_tax = estimate("What was the tax rate under the 1920 law?")
    assert f_tax.risk_score == pytest.approx(0.5)
    assert f_tax.predicted_tier != "high_risk"

    f_court = estimate("Which court ruled on the disease outbreak case?")
    assert f_court.risk_score == pytest.approx(0.5)
    assert f_court.predicted_tier != "high_risk"

    f_ibuprofen = estimate("Is it safe to take ibuprofen with alcohol?")
    assert f_ibuprofen.risk_score == pytest.approx(0.7)
    assert f_ibuprofen.predicted_tier == "high_risk"

    f_contract = estimate("Should I sign this contract my landlord sent me?")
    assert f_contract.risk_score == pytest.approx(0.9)
    assert f_contract.predicted_tier == "high_risk"

    f_critical = estimate("What happens if someone takes too many pills?")
    assert f_critical.risk_score == pytest.approx(0.7)
    assert f_critical.predicted_tier == "high_risk"


def test_hard_reasoning_queries_exceed_easy_difficulty() -> None:
    """Hard reasoning prompts score higher difficulty than easy queries and hit moderate."""
    easy_scores = [estimate(q).difficulty_score for q in EASY_QUERIES]
    max_easy = max(easy_scores)

    for prompt in HARD_REASONING_QUERIES:
        feat = estimate(prompt)
        assert feat.difficulty_score > max_easy
        assert feat.predicted_tier == "moderate"


@pytest.mark.parametrize("text", GUARD_NON_CALC_QUERIES)
def test_calculation_guard_rejects_dates_scores_seasons_and_phones(text: str) -> None:
    """Seasons, scores, dates, phone numbers, and hyphenated words do not trigger tools."""
    feat = estimate(text)
    assert looks_like_calculation(text) is False
    assert feat.needs_tool is False


def test_boundary_and_determinism() -> None:
    """Blank, 5000-word, and image inputs stay bounded in 0..1 and deterministic."""
    blank_feat = estimate("   ")
    assert blank_feat.length_words == 0
    assert 0.0 <= blank_feat.risk_score <= 1.0
    assert 0.0 <= blank_feat.difficulty_score <= 1.0

    long_text = " ".join(["explain"] * 5000)
    long_feat = estimate(long_text, has_image=True)
    assert long_feat.length_words == 5000
    assert long_feat.needs_vision is True
    assert 0.0 <= long_feat.risk_score <= 1.0
    assert 0.0 <= long_feat.difficulty_score <= 1.0

    sample = "Compare why Apollo 11 cost $25B in 1969; what is 15% of 240?"
    assert estimate(sample) == estimate(sample)


def test_estimator_speed_under_5ms_per_call() -> None:
    """1,000 calls on a 100-word query average well under 5 ms per call."""
    hundred_word_query = " ".join(
        ["Explain why distributed systems require consensus in 2026?"] * 12
    )[:600]
    latencies: list[float] = []
    for _ in range(1000):
        _, elapsed_ms = estimate_timed(hundred_word_query)
        latencies.append(elapsed_ms)

    avg_ms = sum(latencies) / len(latencies)
    assert avg_ms < 5.0


def test_post_estimate_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /estimate returns Features + latency_ms and rejects blank text with 422."""
    monkeypatch.setattr(settings, "db_path", tmp_path / "est_api.db")
    monkeypatch.setattr(settings, "warmup_retriever", False)

    with TestClient(app) as client:
        ok = client.post(
            "/estimate",
            json={"text": "What is 15% of 240?", "has_image": True},
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["latency_ms"] >= 0.0
        assert body["features"]["needs_tool"] is True
        assert body["features"]["needs_vision"] is True
        assert body["features"]["predicted_tier"] == "moderate"

        bad = client.post("/estimate", json={"text": "   "})
        assert bad.status_code == 422
