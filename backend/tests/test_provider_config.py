"""Offline tests for real provider config loading, pricing checks, and smoke-test prep."""

import json
from pathlib import Path

import httpx
import pytest

from app.config import load_settings
from app.llm.factory import SUPPORTED_ROLES, get_client, inspect_provider_config
from app.llm.mock import MockLLMClient
from app.llm.openai_compatible import OpenAICompatibleClient
from app.llm.pricing import compute_cost, is_placeholder_pricing, load_price_table
from app.retrieval.embedder import HashingEmbedder
from app.retrieval.index import DenseIndex
from app.retrieval.service import retrieve
from scripts.run_benchmark import load_benchmark_items, run_benchmark


def test_provider_config_loading_and_factory_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configured per-role env vars construct OpenAICompatibleClient with cache disabled."""
    monkeypatch.setenv("LLM_MOCK", "false")
    monkeypatch.delenv("LLM_CACHE_ENABLED", raising=False)
    for role, model in (
        ("SMALL", "test-small-model"),
        ("MEDIUM", "test-medium-model"),
        ("LARGE", "test-large-model"),
        ("VERIFIER", "test-verifier-model"),
    ):
        monkeypatch.setenv(f"LLM_{role}_BASE_URL", "https://example.invalid/v1")
        monkeypatch.setenv(f"LLM_{role}_API_KEY", f"dummy-secret-{role.lower()}")
        monkeypatch.setenv(f"LLM_{role}_MODEL", model)

    cfg = load_settings()
    assert cfg.llm_mock is False
    assert cfg.llm_cache_enabled is False

    readiness = inspect_provider_config(cfg)
    serialized = json.dumps(readiness)
    for role in SUPPORTED_ROLES:
        assert readiness[role]["configured"] is True
        assert readiness[role]["api_key_set"] is True
        assert readiness[role]["endpoint"] == "https://example.invalid/v1"
        assert f"dummy-secret-{role}" not in serialized

        client = get_client(role, cfg=cfg)
        assert isinstance(client, OpenAICompatibleClient)
        assert client.cache_enabled is False
        assert client.model == f"test-{role}-model"


def test_missing_credentials_and_url_userinfo_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing credentials error cleanly without exposing secrets; URL userinfo is redacted."""
    monkeypatch.setenv("LLM_MOCK", "false")
    monkeypatch.setenv("LLM_SMALL_BASE_URL", "https://user:secret-token@example.invalid/v1?key=abc")
    monkeypatch.setenv("LLM_SMALL_API_KEY", "")
    monkeypatch.setenv("LLM_SMALL_MODEL", "llama3.2:3b")

    cfg = load_settings()
    readiness = inspect_provider_config(cfg)
    assert readiness["small"]["configured"] is False
    assert readiness["small"]["missing"] == ["LLM_SMALL_API_KEY"]
    assert "secret-token" not in readiness["small"]["endpoint"]
    assert "key=abc" not in readiness["small"]["endpoint"]
    assert readiness["small"]["endpoint"] == "https://example.invalid/v1"

    with pytest.raises(ValueError) as exc_info:
        get_client("small", cfg=cfg)
    assert "LLM_SMALL_API_KEY" in str(exc_info.value)


def test_placeholder_pricing_detection_and_mock_compatibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Placeholder pricing is detected honestly while MockLLMClient continues working."""
    table = load_price_table()
    assert is_placeholder_pricing(table) is True

    configured = {
        "small": {"input_per_1m_tokens": 0.15, "output_per_1m_tokens": 0.60},
        "medium": {"input_per_1m_tokens": 0.50, "output_per_1m_tokens": 1.50},
        "large": {"input_per_1m_tokens": 2.50, "output_per_1m_tokens": 10.00},
        "verifier": {"input_per_1m_tokens": 0.15, "output_per_1m_tokens": 0.60},
    }
    assert is_placeholder_pricing(configured) is False
    assert compute_cost("small", 1000, 500, price_table=configured) == pytest.approx(0.00045)

    monkeypatch.setenv("LLM_MOCK", "true")
    cfg = load_settings()
    mock_client = get_client("small", cfg=cfg)
    assert isinstance(mock_client, MockLLMClient)
    res = mock_client.generate("ping")
    assert res.text == "mock answer"
    assert res.error is None


def test_benchmark_runner_tuning_smoke_and_non_overwriting_run_tag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Benchmark runner loads 5 tuning items and writes isolated run-tagged artifacts."""
    bench_path = Path(__file__).resolve().parents[2] / "data" / "benchmark" / "benchmark.jsonl"
    items = load_benchmark_items(bench_path, split="tuning", max_items=5)
    assert len(items) == 5
    assert all(item.split == "tuning" for item in items)

    passages = [
        {"passage_id": "p0", "title": "History", "text": "Historical background passage."}
    ]
    embedder = HashingEmbedder(dim=64)
    index = DenseIndex.build(passages, embedder)

    def offline_retriever(q: str, top_k: int = 3, cfg=None):
        return retrieve(q, top_k=top_k, cfg=cfg, embedder=embedder, index=index, passages=passages)

    cfg = load_settings()
    cfg.db_path = tmp_path / "smoke_test.db"
    cfg.llm_mock = True
    cfg.llm_cache_enabled = False
    cfg.warmup_retriever = False

    monkeypatch.setattr("app.executor.runner.default_retrieve", offline_retriever)
    monkeypatch.setattr("app.gateway.service.default_retrieve", offline_retriever)

    baseline = run_benchmark(
        split="tuning",
        pipelines=("always_small",),
        dataset_path=bench_path,
        output_dir=tmp_path,
        cfg=cfg,
        max_items=2,
        retriever=offline_retriever,
    )
    tagged = run_benchmark(
        split="tuning",
        pipelines=("always_small", "always_large", "fixed_rag", "neuroroute_rules"),
        dataset_path=bench_path,
        output_dir=tmp_path,
        cfg=cfg,
        max_items=5,
        retriever=offline_retriever,
        run_tag="smoke_v1",
    )

    assert baseline["summary_json_path"].name == "summary_tuning.json"
    assert tagged["summary_json_path"].name == "summary_tuning_smoke_v1.json"
    assert tagged["raw_csv_path"].name == "raw_results_tuning_smoke_v1.csv"
    assert baseline["summary_json_path"].exists()
    assert tagged["summary_json_path"].exists()
    assert tagged["summary_payload"]["execution_mode"] == "mock"
    assert tagged["summary_payload"]["llm_cache_enabled"] is False
    assert "providers" in tagged["summary_payload"]


def test_local_ollama_env_config_and_chat_completions_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Local Ollama .env maps all 4 roles cleanly to /v1/chat/completions without cloud keys."""
    for role in ("SMALL", "MEDIUM", "LARGE", "VERIFIER"):
        monkeypatch.setenv(f"LLM_{role}_BASE_URL", "http://localhost:11434/v1")
        monkeypatch.setenv(f"LLM_{role}_API_KEY", "local")
        monkeypatch.setenv(f"LLM_{role}_MODEL", "llama3.2:3b")
    monkeypatch.setenv("LLM_MOCK", "false")
    monkeypatch.setenv("LLM_CACHE_ENABLED", "false")

    cfg = load_settings()
    assert cfg.llm_mock is False
    assert cfg.llm_cache_enabled is False

    readiness = inspect_provider_config(cfg)
    for role in SUPPORTED_ROLES:
        assert readiness[role]["configured"] is True
        assert readiness[role]["endpoint"] == "http://localhost:11434/v1"
        assert readiness[role]["model"] == "llama3.2:3b"

    client = get_client("small", cfg=cfg)
    assert isinstance(client, OpenAICompatibleClient)
    assert client.cache_enabled is False

    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Local mock-transport reply"}}],
                "usage": {"prompt_tokens": 6, "completion_tokens": 3},
            },
        )

    client.transport = httpx.MockTransport(handler)
    resp = client.generate("Ping")
    assert seen_urls == ["http://localhost:11434/v1/chat/completions"]
    assert resp.text == "Local mock-transport reply"
    assert resp.error is None
