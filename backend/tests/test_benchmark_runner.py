"""Offline tests for the benchmark evaluation runner (scripts/run_benchmark.py)."""

import csv
import json
from pathlib import Path

import pytest

from app.config import load_settings
from app.retrieval.embedder import HashingEmbedder
from app.retrieval.index import DenseIndex
from app.retrieval.service import retrieve
from app.telemetry.store import list_traces
from scripts.run_benchmark import load_benchmark_items, run_benchmark

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REAL_BENCHMARK = _REPO_ROOT / "data" / "benchmark" / "benchmark.jsonl"

_MINI_PASSAGES = [
    {
        "passage_id": "p000000",
        "title": "Super_Bowl_50",
        "text": "The Denver Broncos represented the AFC at Super Bowl 50.",
    },
    {
        "passage_id": "p000001",
        "title": "Water",
        "text": "Pure water has chemical formula H2O and freezes at 0 Celsius.",
    },
]


def _make_offline_retriever():
    embedder = HashingEmbedder(dim=128)
    index = DenseIndex.build(_MINI_PASSAGES, embedder)

    def offline_retriever(query_text: str, top_k: int = 3, cfg=None):
        return retrieve(
            query_text,
            top_k=top_k,
            cfg=cfg,
            embedder=embedder,
            index=index,
            passages=_MINI_PASSAGES,
        )

    return offline_retriever


def test_load_existing_benchmark_tuning_and_test_splits() -> None:
    """Runner loads existing benchmark.jsonl and isolates tuning vs test splits cleanly."""
    tuning = load_benchmark_items(_REAL_BENCHMARK, split="tuning")
    test = load_benchmark_items(_REAL_BENCHMARK, split="test")

    assert len(tuning) == 85
    assert len(test) == 85
    assert all(item.split == "tuning" for item in tuning)
    assert all(item.split == "test" for item in test)
    assert {item.id for item in tuning}.isdisjoint({item.id for item in test})


def test_run_benchmark_all_pipelines_mocked_and_outputs_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All 4 pipelines execute, grade via grading.grade, persist traces, and write JSON/CSV."""
    cfg = load_settings()
    cfg.db_path = tmp_path / "bench.db"
    cfg.llm_mock = True
    cfg.llm_cache_enabled = False

    grade_calls = {"count": 0}
    from app.evaluation.grading import grade as real_grade

    def spy_grade(item, answer):
        grade_calls["count"] += 1
        return real_grade(item, answer)

    monkeypatch.setattr("scripts.run_benchmark.grade", spy_grade)
    monkeypatch.setattr("scripts.run_benchmark.is_placeholder_pricing", lambda: True)

    out_dir = tmp_path / "results"
    result = run_benchmark(
        split="tuning",
        pipelines=("always_small", "always_large", "fixed_rag", "neuroroute_rules"),
        dataset_path=_REAL_BENCHMARK,
        output_dir=out_dir,
        cfg=cfg,
        max_items=6,
        retriever=_make_offline_retriever(),
    )

    assert grade_calls["count"] == 24  # 4 pipelines * 6 items
    assert result["raw_json_path"].exists()
    assert result["raw_csv_path"].exists()
    assert result["summary_json_path"].exists()
    assert result["summary_csv_path"].exists()

    summary = json.loads(result["summary_json_path"].read_text(encoding="utf-8"))
    assert summary["split"] == "tuning"
    assert summary["execution_mode"] == "mock"
    assert summary["llm_cache_enabled"] is False
    assert summary["cost_available"] is False
    assert len(summary["summaries"]) == 4

    for entry in summary["summaries"]:
        assert entry["evaluated_queries"] == 6
        assert entry["total_cost"] is None
        assert entry["avg_cost_per_query"] is None
        assert entry["cost_status"] == "unavailable"
        assert sum(c["evaluated_queries"] for c in entry["by_category"].values()) == 6

    with result["summary_csv_path"].open("r", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 4
    assert all(row["total_cost"] == "unavailable" for row in csv_rows)

    stored_small = list_traces(pipeline_name="always_small", db_path=cfg.db_path)
    assert len(stored_small) == 6
    assert all(trace.correct is not None for trace in stored_small)


def test_run_benchmark_reports_notional_costs_when_pricing_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When non-zero pricing is configured, runner aggregates real notional costs."""
    test_table = {
        "small": {"input_per_1m_tokens": 1.0, "output_per_1m_tokens": 2.0},
        "medium": {"input_per_1m_tokens": 3.0, "output_per_1m_tokens": 6.0},
        "large": {"input_per_1m_tokens": 10.0, "output_per_1m_tokens": 20.0},
        "verifier": {"input_per_1m_tokens": 5.0, "output_per_1m_tokens": 10.0},
    }
    monkeypatch.setattr(
        "app.llm.mock.compute_cost",
        lambda role, i, o: (i / 1_000_000) * test_table[role]["input_per_1m_tokens"]
        + (o / 1_000_000) * test_table[role]["output_per_1m_tokens"],
    )
    monkeypatch.setattr("scripts.run_benchmark.is_placeholder_pricing", lambda: False)

    cfg = load_settings()
    cfg.db_path = tmp_path / "bench_priced.db"
    cfg.llm_mock = True

    result = run_benchmark(
        split="test",
        pipelines=("always_small", "always_large"),
        dataset_path=_REAL_BENCHMARK,
        output_dir=tmp_path / "priced_results",
        cfg=cfg,
        max_items=4,
        retriever=_make_offline_retriever(),
    )

    payload = result["summary_payload"]
    assert payload["split"] == "test"
    assert payload["config"]["llm_timeout_s"] == cfg.llm_timeout_s
    assert payload["cost_available"] is True
    small_sum, large_sum = payload["summaries"]
    assert small_sum["cost_status"] == "notional"
    assert small_sum["total_cost"] is not None and small_sum["total_cost"] > 0.0
    assert large_sum["total_cost"] > small_sum["total_cost"]
