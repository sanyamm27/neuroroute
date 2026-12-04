"""Reproducible benchmark evaluation runner executing existing NeuroRoute pipelines."""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Callable, Optional

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.config import Settings, load_settings  # noqa: E402
from app.evaluation.grading import grade  # noqa: E402
from app.evaluation.schemas import BenchmarkItem  # noqa: E402
from app.gateway.service import AVAILABLE_PIPELINES, handle_query  # noqa: E402
from app.llm.factory import inspect_provider_config  # noqa: E402
from app.llm.pricing import is_placeholder_pricing  # noqa: E402
from app.telemetry.db import init_db  # noqa: E402
from app.telemetry.store import save_trace  # noqa: E402

_REPO_ROOT = _BACKEND_DIR.parent
_DEFAULT_DATASET = _REPO_ROOT / "data" / "benchmark" / "benchmark.jsonl"
_DEFAULT_OUTPUT_DIR = _BACKEND_DIR / "eval" / "results"
_DEFAULT_PIPELINES = ("always_small", "always_large", "fixed_rag", "neuroroute_rules")


def load_benchmark_items(
    dataset_path: Path,
    split: str,
    max_items: Optional[int] = None,
) -> list[BenchmarkItem]:
    """Load and validate BenchmarkItems from JSONL filtered to the requested split."""
    if split not in {"tuning", "test"}:
        raise ValueError(f"Unsupported split {split!r}. Expected 'tuning' or 'test'.")
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Benchmark dataset not found at {dataset_path}. Run build_benchmark.py first."
        )

    items = [
        BenchmarkItem.model_validate_json(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    filtered = [item for item in items if item.split == split]
    if max_items is not None:
        if max_items <= 0:
            raise ValueError("max_items must be positive when provided.")
        filtered = filtered[:max_items]
    return filtered


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute nearest-rank percentile from a non-empty sorted list."""
    idx = max(0, min(len(sorted_values) - 1, math.ceil(pct * len(sorted_values)) - 1))
    return sorted_values[idx]


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate query count, accuracy, latency, and honest cost over a list of rows."""
    n = len(rows)
    if n == 0:
        return {
            "evaluated_queries": 0,
            "correct_answers": 0,
            "accuracy": 0.0,
            "mean_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "total_cost": None,
            "avg_cost_per_query": None,
            "cost_status": "unavailable",
        }

    correct_count = sum(1 for row in rows if row["correctness"])
    latencies = sorted(float(row["latency_ms"]) for row in rows)
    available_costs = [float(row["cost"]) for row in rows if row["cost"] is not None]

    if len(available_costs) == 0:
        total_cost: Optional[float] = None
        avg_cost: Optional[float] = None
        cost_status = "unavailable"
    elif len(available_costs) < n:
        total_cost = round(sum(available_costs), 8)
        avg_cost = round(sum(available_costs) / len(available_costs), 8)
        cost_status = "partial"
    else:
        total_cost = round(sum(available_costs), 8)
        avg_cost = round(sum(available_costs) / n, 8)
        cost_status = "notional"

    return {
        "evaluated_queries": n,
        "correct_answers": correct_count,
        "accuracy": round(correct_count / n, 4),
        "mean_latency_ms": round(statistics.fmean(latencies), 4),
        "p95_latency_ms": round(_percentile(latencies, 0.95), 4),
        "total_cost": total_cost,
        "avg_cost_per_query": avg_cost,
        "cost_status": cost_status,
    }


def run_benchmark(
    *,
    split: str = "tuning",
    pipelines: tuple[str, ...] = _DEFAULT_PIPELINES,
    dataset_path: Path = _DEFAULT_DATASET,
    output_dir: Path = _DEFAULT_OUTPUT_DIR,
    cfg: Optional[Settings] = None,
    max_items: Optional[int] = None,
    retriever: Optional[Callable[..., Any]] = None,
    run_tag: Optional[str] = None,
) -> dict[str, Any]:
    """Execute selected pipelines on a benchmark split, grade, and write reports."""
    for name in pipelines:
        if name not in AVAILABLE_PIPELINES:
            raise ValueError(
                f"Unknown pipeline {name!r}. Available: {', '.join(AVAILABLE_PIPELINES)}."
            )

    active_cfg = cfg if cfg is not None else load_settings()
    items = load_benchmark_items(dataset_path, split=split, max_items=max_items)
    init_db(active_cfg.db_path)

    placeholder_costs = is_placeholder_pricing()
    raw_rows: list[dict[str, Any]] = []

    for pipeline_name in pipelines:
        for item in items:
            trace = handle_query(
                text=item.question,
                pipeline_name=pipeline_name,
                cfg=active_cfg,
                retriever=retriever,
            )
            grade_result = grade(item, trace.final_answer)
            trace.correct = grade_result.correct
            save_trace(trace, db_path=active_cfg.db_path)

            first_error = next(
                (r.error for r in trace.step_results if r.error is not None),
                None,
            )
            has_step_error = first_error is not None
            if placeholder_costs or (has_step_error and trace.total_cost == 0.0):
                row_cost: Optional[float] = None
                row_cost_status = (
                    "unavailable_placeholder_pricing"
                    if placeholder_costs
                    else "unavailable_step_error"
                )
            else:
                row_cost = round(trace.total_cost, 8)
                row_cost_status = "notional"

            raw_rows.append(
                {
                    "item_id": item.id,
                    "category": item.category,
                    "subtype": item.subtype,
                    "pipeline_name": pipeline_name,
                    "split": item.split,
                    "generated_answer": trace.final_answer,
                    "grading_kind": item.grading,
                    "correctness": grade_result.correct,
                    "grading_detail": grade_result.detail,
                    "latency_ms": round(trace.total_latency_ms, 4),
                    "cost": row_cost,
                    "cost_status": row_cost_status,
                    "error": first_error,
                }
            )

    pipeline_summaries: list[dict[str, Any]] = []
    for pipeline_name in pipelines:
        p_rows = [row for row in raw_rows if row["pipeline_name"] == pipeline_name]
        overall = _summarize_rows(p_rows)
        categories = sorted({str(row["category"]) for row in p_rows})
        by_category = {
            cat: _summarize_rows([row for row in p_rows if row["category"] == cat])
            for cat in categories
        }
        pipeline_summaries.append(
            {
                "pipeline_name": pipeline_name,
                **overall,
                "by_category": by_category,
            }
        )

    summary_payload = {
        "date": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "run_tag": run_tag,
        "dataset_path": str(dataset_path),
        "pipelines": list(pipelines),
        "execution_mode": "mock" if active_cfg.llm_mock else "live",
        "llm_mock": active_cfg.llm_mock,
        "providers": inspect_provider_config(active_cfg),
        "llm_cache_enabled": active_cfg.llm_cache_enabled,
        "latency_note": (
            "LLM response cache is enabled; cached responses report 0.0ms and do not reflect live latency."
            if active_cfg.llm_cache_enabled
            else "LLM response cache disabled (live/simulated step timing)."
        ),
        "cost_available": not placeholder_costs,
        "cost_note": (
            "Cost reported as unavailable because pricing.json still contains placeholder 0.0 rates."
            if placeholder_costs
            else "Costs computed from notional per-token pricing in pricing.json."
        ),
        "config": {
            "max_items": max_items,
            "db_path": str(active_cfg.db_path),
            "retrieval_top_k": active_cfg.retrieval_top_k,
            "llm_timeout_s": active_cfg.llm_timeout_s,
            "llm_max_retries": active_cfg.llm_max_retries,
            "llm_initial_backoff_s": active_cfg.llm_initial_backoff_s,
            "llm_max_backoff_s": active_cfg.llm_max_backoff_s,
            "escalation_enabled": active_cfg.escalation_enabled,
            "max_escalations": active_cfg.max_escalations,
            "strict_cost_budget": active_cfg.strict_cost_budget,
        },
        "summaries": pipeline_summaries,
    }

    suffix = f"_{run_tag.strip()}" if run_tag and run_tag.strip() else ""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_json_path = output_dir / f"raw_results_{split}{suffix}.json"
    raw_csv_path = output_dir / f"raw_results_{split}{suffix}.csv"
    summary_json_path = output_dir / f"summary_{split}{suffix}.json"
    summary_csv_path = output_dir / f"summary_{split}{suffix}.csv"

    raw_json_path.write_text(
        json.dumps(raw_rows, indent=2) + "\n", encoding="utf-8"
    )
    summary_json_path.write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )

    raw_fields = [
        "item_id",
        "category",
        "subtype",
        "pipeline_name",
        "split",
        "generated_answer",
        "grading_kind",
        "correctness",
        "grading_detail",
        "latency_ms",
        "cost",
        "cost_status",
        "error",
    ]
    with raw_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=raw_fields)
        writer.writeheader()
        for row in raw_rows:
            csv_row = dict(row)
            csv_row["cost"] = "unavailable" if row["cost"] is None else row["cost"]
            writer.writerow(csv_row)

    summary_fields = [
        "pipeline_name",
        "evaluated_queries",
        "correct_answers",
        "accuracy",
        "mean_latency_ms",
        "p95_latency_ms",
        "total_cost",
        "avg_cost_per_query",
        "cost_status",
    ]
    with summary_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for entry in pipeline_summaries:
            csv_entry = {k: entry[k] for k in summary_fields}
            if csv_entry["total_cost"] is None:
                csv_entry["total_cost"] = "unavailable"
            if csv_entry["avg_cost_per_query"] is None:
                csv_entry["avg_cost_per_query"] = "unavailable"
            writer.writerow(csv_entry)

    return {
        "raw_json_path": raw_json_path,
        "raw_csv_path": raw_csv_path,
        "summary_json_path": summary_json_path,
        "summary_csv_path": summary_csv_path,
        "summary_payload": summary_payload,
        "raw_rows": raw_rows,
    }


def main() -> int:
    """CLI entrypoint for running benchmark evaluations."""
    parser = argparse.ArgumentParser(description="Run NeuroRoute benchmark evaluation.")
    parser.add_argument(
        "--split",
        choices=("tuning", "test"),
        default="tuning",
        help="Benchmark split to evaluate (default: tuning).",
    )
    parser.add_argument(
        "--pipelines",
        nargs="+",
        default=list(_DEFAULT_PIPELINES),
        help="Pipeline names to run.",
    )
    parser.add_argument("--dataset", type=Path, default=_DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=_DEFAULT_OUTPUT_DIR)
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument(
        "--run-tag",
        type=str,
        default=None,
        help="Optional suffix added to output filenames so previous runs are never overwritten.",
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Enable deterministic LLM response cache (off by default).",
    )
    args = parser.parse_args()

    cfg = load_settings()
    if args.db_path is not None:
        cfg.db_path = args.db_path
    cfg.llm_cache_enabled = bool(args.use_cache)

    result = run_benchmark(
        split=args.split,
        pipelines=tuple(args.pipelines),
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        cfg=cfg,
        max_items=args.max_items,
        run_tag=args.run_tag,
    )

    payload = result["summary_payload"]
    print(
        f"Benchmark completed: split={payload['split']} mode={payload['execution_mode']} "
        f"cache={payload['llm_cache_enabled']} cost_available={payload['cost_available']}"
    )
    print(f"Summary JSON: {result['summary_json_path']}")
    print(f"Raw CSV: {result['raw_csv_path']}")
    print(json.dumps(payload["summaries"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
