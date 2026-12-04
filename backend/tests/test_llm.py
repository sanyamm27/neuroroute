"""Offline unit tests for the provider-agnostic LLM client and pricing."""

import json

import httpx
import pytest

from app.config import load_settings
from app.llm.base import LLMResponse
from app.llm.factory import get_client
from app.llm.mock import MockLLMClient
from app.llm.openai_compatible import OpenAICompatibleClient
from app.llm.pricing import compute_cost


def test_successful_response_parsed_with_tokens_and_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    """Valid OpenAI-compatible JSON populates LLMResponse with usage and notional cost."""
    test_table = {
        "small": {"input_per_1m_tokens": 1.0, "output_per_1m_tokens": 2.0},
    }
    monkeypatch.setattr("app.llm.openai_compatible.compute_cost", lambda r, i, o: compute_cost(r, i, o, test_table))

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "test-small"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "Paris"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            },
        )

    client = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test-secret",
        model="test-small",
        transport=httpx.MockTransport(handler),
        backoff_s=0.0,
    )
    resp = client.generate("Capital of France?", system="Be concise.")

    assert isinstance(resp, LLMResponse)
    assert resp.text == "Paris"
    assert resp.role == "small"
    assert resp.model == "test-small"
    assert resp.input_tokens == 100
    assert resp.output_tokens == 50
    assert resp.usage_estimated is False
    assert resp.latency_ms >= 0.0
    # (100/1e6)*1.0 + (50/1e6)*2.0 = 0.0002
    assert resp.cost == pytest.approx(0.0002)
    assert resp.error is None


def test_missing_usage_triggers_estimation() -> None:
    """Missing usage field estimates tokens via ceil(len(text)/4) and sets usage_estimated=True."""
    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Hello!"}}]},
        )

    client = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test-secret",
        model="test-small",
        transport=httpx.MockTransport(handler),
        backoff_s=0.0,
    )
    resp = client.generate("12345")  # len=5 -> ceil(5/4) = 2; "Hello!" len=6 -> ceil(6/4) = 2

    assert resp.text == "Hello!"
    assert resp.usage_estimated is True
    assert resp.input_tokens == 2
    assert resp.output_tokens == 2
    assert resp.error is None


def test_429_then_success_retries_once() -> None:
    """HTTP 429 on first attempt retries once and succeeds on second attempt."""
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, json={"error": "rate limited"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "OK"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            },
        )

    client = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test-secret",
        model="test-small",
        transport=httpx.MockTransport(handler),
        backoff_s=0.0,
    )
    resp = client.generate("Say OK")

    assert attempts["count"] == 2
    assert resp.text == "OK"
    assert resp.error is None


def test_persistent_500_returns_error_and_empty_text() -> None:
    """Persistent 5xx exhausts the single retry and returns empty text with error."""
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        attempts["count"] += 1
        return httpx.Response(500, json={"error": "server error"})

    client = OpenAICompatibleClient(
        role="medium",
        base_url="https://api.example.com/v1",
        api_key="sk-test-secret",
        model="test-medium",
        transport=httpx.MockTransport(handler),
        backoff_s=0.0,
    )
    resp = client.generate("Hello")

    assert attempts["count"] == 2
    assert resp.text == ""
    assert resp.error is not None
    assert "500" in resp.error


def test_timeout_returns_error_without_raising() -> None:
    """Read timeouts fail fast in 1 attempt and return an LLMResponse with error set."""
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        raise httpx.ReadTimeout("timed out", request=request)

    client = OpenAICompatibleClient(
        role="large",
        base_url="https://api.example.com/v1",
        api_key="sk-test-secret",
        model="test-large",
        transport=httpx.MockTransport(handler),
        backoff_s=0.0,
    )
    resp = client.generate("Solve this")

    assert attempts["count"] == 1
    assert resp.text == ""
    assert resp.error is not None
    assert "timed out" in resp.error.lower()
    assert "after 1 attempt(s)" in resp.error


def test_api_key_never_appears_in_error_string() -> None:
    """API keys are scrubbed even if an underlying transport exception includes them."""
    secret_key = "sk-super-secret-do-not-leak-12345"

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"auth failed for bearer {secret_key}", request=request)

    client = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key=secret_key,
        model="test-small",
        transport=httpx.MockTransport(handler),
        backoff_s=0.0,
    )
    resp = client.generate("Hi")

    assert resp.text == ""
    assert resp.error is not None
    assert secret_key not in resp.error
    assert "[REDACTED]" in resp.error


def test_mock_llm_client_is_deterministic() -> None:
    """MockLLMClient returns identical output, tokens, and latency across calls."""
    client = MockLLMClient(role="small", canned_text="deterministic reply", simulated_latency_ms=2.5)
    r1 = client.generate("one two three", system="sys prompt")
    r2 = client.generate("one two three", system="sys prompt")

    assert r1 == r2
    assert r1.text == "deterministic reply"
    assert r1.input_tokens == 5
    assert r1.output_tokens == 2
    assert r1.usage_estimated is True
    assert r1.latency_ms == 2.5
    assert r1.error is None


def test_compute_cost_math_for_test_price_table() -> None:
    """compute_cost calculates USD cost accurately from per-1M token rates."""
    test_table = {
        "small": {"input_per_1m_tokens": 0.15, "output_per_1m_tokens": 0.60},
        "large": {"input_per_1m_tokens": 2.50, "output_per_1m_tokens": 10.00},
    }

    small_cost = compute_cost("small", input_tokens=2000, output_tokens=500, price_table=test_table)
    large_cost = compute_cost("large", input_tokens=1_000_000, output_tokens=500_000, price_table=test_table)

    # (2000/1e6)*0.15 + (500/1e6)*0.60 = 0.0003 + 0.0003 = 0.0006
    assert small_cost == pytest.approx(0.0006)
    # 1.0*2.50 + 0.5*10.00 = 7.50
    assert large_cost == pytest.approx(7.50)


def test_get_client_mock_and_unconfigured_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_client returns MockLLMClient when LLM_MOCK=true and raises clearly when unconfigured."""
    monkeypatch.setenv("LLM_MOCK", "true")
    cfg_mock = load_settings()
    client = get_client("small", cfg=cfg_mock)
    assert isinstance(client, MockLLMClient)

    monkeypatch.setenv("LLM_MOCK", "false")
    monkeypatch.setenv("LLM_MEDIUM_BASE_URL", "")
    monkeypatch.setenv("LLM_MEDIUM_API_KEY", "")
    monkeypatch.setenv("LLM_MEDIUM_MODEL", "")
    cfg_live = load_settings()

    with pytest.raises(ValueError) as exc_info:
        get_client("medium", cfg=cfg_live)

    msg = str(exc_info.value)
    assert "LLM_MEDIUM_BASE_URL" in msg
    assert "LLM_MEDIUM_API_KEY" in msg
    assert "LLM_MEDIUM_MODEL" in msg
