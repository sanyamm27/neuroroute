"""Offline tests for LLM client retry, exponential backoff, and response caching."""

from pathlib import Path

import httpx
import pytest

from app.config import load_settings
from app.llm.base import LLMClient
from app.llm.cache import ResponseCache
from app.llm.factory import get_client
from app.llm.mock import MockLLMClient
from app.llm.openai_compatible import OpenAICompatibleClient


def test_retry_on_http_429_succeeds() -> None:
    """HTTP 429 retries up to max_retries and succeeds when upstream recovers."""
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        attempts["count"] += 1
        if attempts["count"] <= 2:
            return httpx.Response(429, json={"error": "rate limited"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "Recovered"}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 1},
            },
        )

    client = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="m-small",
        transport=httpx.MockTransport(handler),
        max_retries=2,
        initial_backoff_s=0.0,
    )
    resp = client.generate("Ping")

    assert attempts["count"] == 3
    assert resp.error is None
    assert resp.text == "Recovered"


def test_retry_on_http_5xx_succeeds() -> None:
    """HTTP 503 retries and succeeds on recovery."""
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(503, json={"error": "unavailable"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "OK"}}]},
        )

    client = OpenAICompatibleClient(
        role="medium",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="m-med",
        transport=httpx.MockTransport(handler),
        max_retries=2,
        initial_backoff_s=0.0,
    )
    resp = client.generate("Hello")

    assert attempts["count"] == 2
    assert resp.error is None
    assert resp.text == "OK"


def test_retry_on_temporary_network_error_succeeds() -> None:
    """Temporary httpx.ConnectError retries and succeeds when connection recovers."""
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise httpx.ConnectError("temporary reset", request=request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "Connected"}}]},
        )

    client = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="m-small",
        transport=httpx.MockTransport(handler),
        max_retries=2,
        initial_backoff_s=0.0,
    )
    resp = client.generate("Hello")

    assert attempts["count"] == 2
    assert resp.error is None
    assert resp.text == "Connected"


@pytest.mark.parametrize("status_code", [400, 401, 404])
def test_no_unnecessary_retry_on_non_retryable_errors(status_code: int) -> None:
    """Non-retryable 4xx responses fail immediately on first attempt."""
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        attempts["count"] += 1
        return httpx.Response(status_code, json={"error": "client error"})

    client = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="m-small",
        transport=httpx.MockTransport(handler),
        max_retries=3,
        initial_backoff_s=0.0,
    )
    resp = client.generate("Bad request")

    assert attempts["count"] == 1
    assert resp.text == ""
    assert resp.error is not None
    assert str(status_code) in resp.error


def test_max_retry_attempts_respected() -> None:
    """Persistent retryable errors stop cleanly after 1 + max_retries attempts."""
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        attempts["count"] += 1
        return httpx.Response(502, json={"error": "bad gateway"})

    client = OpenAICompatibleClient(
        role="large",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="m-large",
        transport=httpx.MockTransport(handler),
        max_retries=3,
        initial_backoff_s=0.0,
    )
    resp = client.generate("Test retries")

    assert attempts["count"] == 4
    assert resp.text == ""
    assert resp.error is not None
    assert "502" in resp.error


def test_exponential_backoff_delays_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    """Backoff doubles per retry and caps at max_backoff_s."""
    sleeps: list[float] = []
    monkeypatch.setattr("app.llm.openai_compatible.time.sleep", lambda s: sleeps.append(s))

    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        return httpx.Response(429, json={"error": "rate limit"})

    client = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="m-small",
        transport=httpx.MockTransport(handler),
        max_retries=3,
        initial_backoff_s=0.1,
        max_backoff_s=0.3,
    )
    resp = client.generate("Backoff test")

    assert resp.error is not None
    assert sleeps == pytest.approx([0.1, 0.2, 0.3])


def test_cache_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cache is off by default in Settings and OpenAICompatibleClient."""
    monkeypatch.delenv("LLM_CACHE_ENABLED", raising=False)
    assert load_settings().llm_cache_enabled is False

    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        calls["count"] += 1
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": f"r{calls['count']}"}}]},
        )

    client = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="m-small",
        transport=httpx.MockTransport(handler),
        initial_backoff_s=0.0,
    )
    assert client.cache_enabled is False
    r1 = client.generate("Same prompt")
    r2 = client.generate("Same prompt")

    assert calls["count"] == 2
    assert r1.text == "r1"
    assert r2.text == "r2"


def test_cache_hit_when_enabled_and_zero_latency(tmp_path: Path) -> None:
    """Enabled cache reuses identical responses across calls and zeros cached latency."""
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        calls["count"] += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "Cached answer"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            },
        )

    cache = ResponseCache(cache_dir=tmp_path / "llm_cache")
    c1 = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="m-small",
        transport=httpx.MockTransport(handler),
        cache_enabled=True,
        cache=cache,
    )
    r1 = c1.generate("Capital of France?", system="Be concise.")
    r2 = c1.generate("Capital of France?", system="Be concise.")

    assert calls["count"] == 1
    assert c1.cache_misses == 1
    assert c1.cache_hits == 1
    assert r1.text == "Cached answer"
    assert r2.text == "Cached answer"
    assert r2.latency_ms == 0.0

    # Disk-backed persistence across fresh client instance sharing same cache_dir.
    c2 = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="m-small",
        transport=httpx.MockTransport(handler),
        cache_enabled=True,
        cache_dir=tmp_path / "llm_cache",
    )
    r3 = c2.generate("Capital of France?", system="Be concise.")
    assert calls["count"] == 1
    assert r3.text == "Cached answer"
    assert r3.latency_ms == 0.0


def test_different_prompts_or_models_produce_separate_cache_entries() -> None:
    """Varying prompt, system, or model name does not collide in cache."""
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        calls["count"] += 1
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": f"ans-{calls['count']}"}}]},
        )

    shared_cache = ResponseCache()
    c_a = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="model-a",
        transport=httpx.MockTransport(handler),
        cache_enabled=True,
        cache=shared_cache,
    )
    c_b = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="model-b",
        transport=httpx.MockTransport(handler),
        cache_enabled=True,
        cache=shared_cache,
    )

    ra1 = c_a.generate("Prompt one")
    ra2 = c_a.generate("Prompt two")
    rb1 = c_b.generate("Prompt one")

    assert calls["count"] == 3
    assert ra1.text == "ans-1"
    assert ra2.text == "ans-2"
    assert rb1.text == "ans-3"


def test_failed_responses_are_not_cached() -> None:
    """Error responses are never written to cache, allowing subsequent recovery."""
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        _ = request
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(400, json={"error": "bad request"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "OK now"}}]},
        )

    client = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="m-small",
        transport=httpx.MockTransport(handler),
        max_retries=0,
        cache_enabled=True,
    )
    r_err = client.generate("Test error")
    r_ok = client.generate("Test error")

    assert calls["count"] == 2
    assert r_err.error is not None
    assert r_ok.error is None
    assert r_ok.text == "OK now"


def test_mock_llm_client_remains_compatible(monkeypatch: pytest.MonkeyPatch) -> None:
    """MockLLMClient satisfies LLMClient protocol and works via get_client when LLM_MOCK=true."""
    mock = MockLLMClient(role="small")
    assert isinstance(mock, LLMClient)
    r = mock.generate("Hello world", system="Be brief")
    assert r.text == "mock answer"
    assert r.error is None

    monkeypatch.setenv("LLM_MOCK", "true")
    cfg = load_settings()
    resolved = get_client("small", cfg=cfg)
    assert isinstance(resolved, MockLLMClient)


def test_task_18b_fix4_read_timeout_no_retry_and_cumulative_failure_latency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 4: read timeouts fail fast (1 attempt), while transient failures report cumulative wall latency."""
    # 1. ReadTimeout does not retry even when max_retries > 0.
    read_attempts = {"count": 0}

    def read_timeout_handler(request: httpx.Request) -> httpx.Response:
        read_attempts["count"] += 1
        raise httpx.ReadTimeout("read timed out", request=request)

    read_client = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="m-small",
        transport=httpx.MockTransport(read_timeout_handler),
        timeout_s=12.5,
        max_retries=2,
        backoff_s=0.05,
        max_backoff_s=0.05,
    )
    read_resp = read_client.generate("Explain gravity")
    assert read_attempts["count"] == 1
    assert read_resp.error is not None
    assert "after 1 attempt(s)" in read_resp.error

    # 2. ConnectTimeout still retries up to max_retries and counts attempts + total wall latency.
    connect_attempts = {"count": 0}

    def connect_timeout_handler(request: httpx.Request) -> httpx.Response:
        connect_attempts["count"] += 1
        raise httpx.ConnectTimeout("connect timed out", request=request)

    fake_clock = {"t": 100.0}
    monkeypatch.setattr("app.llm.openai_compatible.time.perf_counter", lambda: fake_clock["t"])
    monkeypatch.setattr(
        "app.llm.openai_compatible.time.sleep",
        lambda sec: fake_clock.__setitem__("t", fake_clock["t"] + sec),
    )

    retry_client = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="m-small",
        transport=httpx.MockTransport(connect_timeout_handler),
        max_retries=2,
        backoff_s=0.25,
        max_backoff_s=1.0,
    )
    retry_resp = retry_client.generate("Explain gravity")
    assert connect_attempts["count"] == 3
    assert retry_resp.error is not None
    assert "after 3 attempt(s)" in retry_resp.error
    # Backoff delays are 0.25s + 0.50s = 0.75s = 750ms cumulative.
    assert retry_resp.latency_ms == pytest.approx(750.0, abs=1.0)

    # 3. 5xx retries still work and preserve cumulative wall latency across attempts.
    server_attempts = {"count": 0}

    def server_err_handler(request: httpx.Request) -> httpx.Response:
        _ = request
        server_attempts["count"] += 1
        fake_clock["t"] += 0.1
        return httpx.Response(503, json={"error": "busy"})

    fake_clock["t"] = 200.0
    http_client = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="m-small",
        transport=httpx.MockTransport(server_err_handler),
        max_retries=1,
        backoff_s=0.2,
        max_backoff_s=0.2,
    )
    http_resp = http_client.generate("Retry check")
    assert server_attempts["count"] == 2
    assert http_resp.error is not None
    assert "after 2 attempt(s)" in http_resp.error
    # Two 0.1s attempts + one 0.2s backoff = 400ms total.
    assert http_resp.latency_ms == pytest.approx(400.0, abs=1.0)


def test_task_18b_fix4_llm_timeout_s_propagates_to_http_read_timeout_and_connect_error_429_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fix 4 audit: verify LLM_TIMEOUT_S sets HTTP READ timeout and ConnectError/429 keep retrying."""
    monkeypatch.setenv("LLM_MOCK", "false")
    monkeypatch.setenv("LLM_TIMEOUT_S", "240")
    monkeypatch.setenv("LLM_SMALL_BASE_URL", "https://api.example.com/v1")
    monkeypatch.setenv("LLM_SMALL_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_SMALL_MODEL", "m-small")

    cfg = load_settings()
    assert cfg.llm_timeout_s == 240.0
    client = get_client("small", cfg=cfg)
    assert isinstance(client, OpenAICompatibleClient)
    assert client.timeout_s == 240.0

    # 1. Verify actual httpx request extensions carry read=240.0 from LLM_TIMEOUT_S.
    seen_timeouts: list[dict[str, float]] = []

    def timeout_inspect_handler(request: httpx.Request) -> httpx.Response:
        seen_timeouts.append(dict(request.extensions["timeout"]))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "OK"}}]},
        )

    client.transport = httpx.MockTransport(timeout_inspect_handler)
    ok_resp = client.generate("Ping")
    assert ok_resp.error is None
    assert len(seen_timeouts) == 1
    assert seen_timeouts[0]["read"] == 240.0

    # 2. ConnectError preserves retries, reports exact attempt count, and sums wall latency.
    fake_clock = {"t": 10.0}
    monkeypatch.setattr("app.llm.openai_compatible.time.perf_counter", lambda: fake_clock["t"])
    monkeypatch.setattr(
        "app.llm.openai_compatible.time.sleep",
        lambda sec: fake_clock.__setitem__("t", fake_clock["t"] + sec),
    )

    conn_attempts = {"count": 0}

    def connect_err_handler(request: httpx.Request) -> httpx.Response:
        conn_attempts["count"] += 1
        fake_clock["t"] += 0.05
        raise httpx.ConnectError("connection refused", request=request)

    conn_client = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="m-small",
        transport=httpx.MockTransport(connect_err_handler),
        max_retries=2,
        initial_backoff_s=0.1,
        max_backoff_s=1.0,
    )
    conn_resp = conn_client.generate("Ping")
    assert conn_attempts["count"] == 3
    assert conn_resp.error is not None
    assert "after 3 attempt(s)" in conn_resp.error
    # 3 attempts * 0.05s + backoffs (0.1s + 0.2s) = 0.45s = 450ms total.
    assert conn_resp.latency_ms == pytest.approx(450.0, abs=1.0)

    # 3. Persistent HTTP 429 preserves retries, exact attempt count, and cumulative latency.
    rate_attempts = {"count": 0}
    fake_clock["t"] = 50.0

    def rate_limit_handler(request: httpx.Request) -> httpx.Response:
        _ = request
        rate_attempts["count"] += 1
        fake_clock["t"] += 0.05
        return httpx.Response(429, json={"error": "rate limit"})

    rate_client = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="m-small",
        transport=httpx.MockTransport(rate_limit_handler),
        max_retries=2,
        initial_backoff_s=0.1,
        max_backoff_s=1.0,
    )
    rate_resp = rate_client.generate("Rate check")
    assert rate_attempts["count"] == 3
    assert rate_resp.error is not None
    assert "429" in rate_resp.error
    assert "after 3 attempt(s)" in rate_resp.error
    assert rate_resp.latency_ms == pytest.approx(450.0, abs=1.0)

    # 4. Retryable ConnectError followed by ReadTimeout stops immediately without a 3rd attempt.
    mixed_attempts = {"count": 0}
    fake_clock["t"] = 90.0

    def mixed_handler(request: httpx.Request) -> httpx.Response:
        mixed_attempts["count"] += 1
        fake_clock["t"] += 0.1
        if mixed_attempts["count"] == 1:
            raise httpx.ConnectError("transient drop", request=request)
        raise httpx.ReadTimeout("slow model read timeout", request=request)

    mixed_client = OpenAICompatibleClient(
        role="small",
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="m-small",
        transport=httpx.MockTransport(mixed_handler),
        max_retries=2,
        initial_backoff_s=0.2,
        max_backoff_s=1.0,
    )
    mixed_resp = mixed_client.generate("Mixed check")
    assert mixed_attempts["count"] == 2
    assert mixed_resp.error is not None
    assert "after 2 attempt(s)" in mixed_resp.error
    # Two 0.1s attempts + one 0.2s backoff = 400ms total.
    assert mixed_resp.latency_ms == pytest.approx(400.0, abs=1.0)
