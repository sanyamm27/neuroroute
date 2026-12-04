"""Re-grade saved benchmark raw results using the current deterministic grader.

Reads raw per-query results from a completed run without modifying any original
artifacts, applies ``app.evaluation.grading.grade`` identically across all
pipelines, writes comparison outputs into a brand-new directory (refusing to
overwrite existing directories/files), and prints before/after totals by pipeline
and category.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.evaluation.grading import grade  # noqa: E402
from app.evaluation.schemas import BenchmarkItem  # noqa: E402

_REPO_ROOT = _BACKEND_DIR.parent
_DEFAULT_DATASET = _REPO_ROOT / "data" / "benchmark" / "benchmark.jsonl"


def _resolve_raw_json_path(source: Path) -> Path:
    """Resolve a raw_results JSON file path from either a file or a run directory."""
    if source.is_file():
        return source
    if source.is_dir():
        matches = sorted(source.glob("raw_results_*.json"))
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise FileNotFoundError(f"No raw_results_*.json file found in {source}.")
        raise ValueError(
            f"Multiple raw_results_*.json files found in {source}; pass the exact file path."
        )
    raise FileNotFoundError(f"Input path does not exist: {source}.")


def _load_benchmark_index(dataset_path: Path) -> dict[str, BenchmarkItem]:
    """Load all BenchmarkItems keyed by item ID."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found at {dataset_path}.")
    items: dict[str, BenchmarkItem] = {}
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = BenchmarkItem.model_validate_json(line)
        items[item.id] = item
    return items


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute before/after accuracy counts and deltas for a group of regraded rows."""
    n = len(rows)
    old_correct = sum(1 for r in rows if r["old_correctness"])
    new_correct = sum(1 for r in rows if r["new_correctness"])
    old_acc = round(old_correct / n, 4) if n else 0.0
    new_acc = round(new_correct / n, 4) if n else 0.0
    return {
        "evaluated_queries": n,
        "old_correct_answers": old_correct,
        "new_correct_answers": new_correct,
        "delta_correct": new_correct - old_correct,
        "old_accuracy": old_acc,
        "new_accuracy": new_acc,
        "delta_accuracy": round(new_acc - old_acc, 4),
    }


def regrade_run(
    *,
    input_path: Path,
    output_dir: Path,
    dataset_path: Path = _DEFAULT_DATASET,
) -> dict[str, Any]:
    """Re-grade all rows from input_path and write new outputs to output_dir."""
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {output_dir}"
        )

    raw_json_path = _resolve_raw_json_path(input_path)
    if raw_json_path.resolve().parent == output_dir.resolve():
        raise ValueError("Output directory must be distinct from the source run directory.")

    raw_rows = json.loads(raw_json_path.read_text(encoding="utf-8"))
    if not isinstance(raw_rows, list) or not raw_rows:
        raise ValueError(f"Expected non-empty JSON list in {raw_json_path}.")

    bench_by_id = _load_benchmark_index(dataset_path)

    regraded_rows: list[dict[str, Any]] = []
    changed_rows: list[dict[str, Any]] = []
    pipelines_order: list[str] = []

    for row in raw_rows:
        item_id = str(row["item_id"])
        if item_id not in bench_by_id:
            raise KeyError(f"Item ID {item_id!r} not found in dataset {dataset_path}.")
        item = bench_by_id[item_id]

        pipeline_name = str(row["pipeline_name"])
        if pipeline_name not in pipelines_order:
            pipelines_order.append(pipeline_name)

        old_correct = bool(row["correctness"])
        old_detail = str(row.get("grading_detail", ""))
        answer = str(row.get("generated_answer") or "")

        new_result = grade(item, answer)
        changed = old_correct != new_result.correct

        regraded_entry = {
            "item_id": item_id,
            "category": row["category"],
            "subtype": row.get("subtype"),
            "pipeline_name": pipeline_name,
            "split": row.get("split", item.split),
            "generated_answer": answer,
            "grading_kind": row.get("grading_kind", item.grading),
            "old_correctness": old_correct,
            "new_correctness": new_result.correct,
            "changed": changed,
            "old_grading_detail": old_detail,
            "new_grading_detail": new_result.detail,
            "latency_ms": row.get("latency_ms"),
            "cost": row.get("cost"),
            "cost_status": row.get("cost_status"),
            "error": row.get("error"),
        }
        regraded_rows.append(regraded_entry)

        if changed:
            changed_rows.append(
                {
                    "item_id": item_id,
                    "category": row["category"],
                    "pipeline_name": pipeline_name,
                    "old_correctness": old_correct,
                    "new_correctness": new_result.correct,
                    "direction": f"{old_correct} -> {new_result.correct}",
                    "old_grading_detail": old_detail,
                    "new_grading_detail": new_result.detail,
                    "generated_answer": answer,
                }
            )

    pipeline_summaries: list[dict[str, Any]] = []
    for pipeline_name in pipelines_order:
        p_rows = [r for r in regraded_rows if r["pipeline_name"] == pipeline_name]
        categories = sorted({str(r["category"]) for r in p_rows})
        by_category = {
            cat: _summarize_group([r for r in p_rows if r["category"] == cat])
            for cat in categories
        }
        pipeline_summaries.append(
            {
                "pipeline_name": pipeline_name,
                **_summarize_group(p_rows),
                "by_category": by_category,
            }
        )

    summary_payload = {
        "date": datetime.now(timezone.utc).isoformat(),
        "source_raw_path": str(raw_json_path.resolve()),
        "dataset_path": str(dataset_path.resolve()),
        "total_records": len(regraded_rows),
        "changed_count": len(changed_rows),
        "summaries": pipeline_summaries,
        "changed_items": changed_rows,
    }

    output_dir.mkdir(parents=True, exist_ok=False)

    regraded_json_path = output_dir / "regraded_raw_results.json"
    regraded_csv_path = output_dir / "regraded_raw_results.csv"
    changed_json_path = output_dir / "changed_items.json"
    changed_csv_path = output_dir / "changed_items.csv"
    summary_json_path = output_dir / "regrade_summary.json"
    summary_csv_path = output_dir / "regrade_summary.csv"

    regraded_json_path.write_text(
        json.dumps(regraded_rows, indent=2) + "\n", encoding="utf-8"
    )
    changed_json_path.write_text(
        json.dumps(changed_rows, indent=2) + "\n", encoding="utf-8"
    )
    summary_json_path.write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )

    regraded_fields = [
        "item_id",
        "category",
        "subtype",
        "pipeline_name",
        "split",
        "generated_answer",
        "grading_kind",
        "old_correctness",
        "new_correctness",
        "changed",
        "old_grading_detail",
        "new_grading_detail",
        "latency_ms",
        "cost",
        "cost_status",
        "error",
    ]
    with regraded_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=regraded_fields)
        writer.writeheader()
        for entry in regraded_rows:
            csv_entry = dict(entry)
            if csv_entry["cost"] is None:
                csv_entry["cost"] = "unavailable"
            writer.writerow(csv_entry)

    changed_fields = [
        "item_id",
        "category",
        "pipeline_name",
        "old_correctness",
        "new_correctness",
        "direction",
        "old_grading_detail",
        "new_grading_detail",
        "generated_answer",
    ]
    with changed_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=changed_fields)
        writer.writeheader()
        writer.writerows(changed_rows)

    summary_fields = [
        "pipeline_name",
        "scope",
        "evaluated_queries",
        "old_correct_answers",
        "new_correct_answers",
        "delta_correct",
        "old_accuracy",
        "new_accuracy",
        "delta_accuracy",
    ]
    with summary_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for entry in pipeline_summaries:
            writer.writerow(
                {
                    "pipeline_name": entry["pipeline_name"],
                    "scope": "overall",
                    **{k: entry[k] for k in summary_fields[2:]},
                }
            )
            for cat, cat_stats in entry["by_category"].items():
                writer.writerow(
                    {
                        "pipeline_name": entry["pipeline_name"],
                        "scope": cat,
                        **{k: cat_stats[k] for k in summary_fields[2:]},
                    }
                )

    return {
        "output_dir": output_dir,
        "summary_payload": summary_payload,
        "summary_json_path": summary_json_path,
        "changed_json_path": changed_json_path,
        "regraded_json_path": regraded_json_path,
    }


def _print_comparison(summary_payload: dict[str, Any]) -> None:
    """Print before/after totals per pipeline and category plus changed verdicts."""
    print(
        f"Regraded {summary_payload['total_records']} records "
        f"({summary_payload['changed_count']} verdict changes)."
    )
    print("\nBefore/After Totals (Pipeline & Category):")
    for p in summary_payload["summaries"]:
        print(
            f"  {p['pipeline_name']:18s} [overall] : "
            f"{p['old_correct_answers']:2d}/{p['evaluated_queries']} ({p['old_accuracy']:.4f}) -> "
            f"{p['new_correct_answers']:2d}/{p['evaluated_queries']} ({p['new_accuracy']:.4f}) "
            f"[delta={p['delta_correct']:+d}]"
        )
        for cat, cs in p["by_category"].items():
            print(
                f"    - {cat:18s}: "
                f"{cs['old_correct_answers']:2d}/{cs['evaluated_queries']} ({cs['old_accuracy']:.4f}) -> "
                f"{cs['new_correct_answers']:2d}/{cs['evaluated_queries']} ({cs['new_accuracy']:.4f}) "
                f"[delta={cs['delta_correct']:+d}]"
            )

    print("\nChanged Items:")
    if not summary_payload["changed_items"]:
        print("  None")
        return
    for ch in summary_payload["changed_items"]:
        print(
            f"  {ch['item_id']} | {ch['pipeline_name']:16s} | {ch['category']:17s} | "
            f"{ch['direction']} | old={ch['old_grading_detail']!r} -> new={ch['new_grading_detail']!r}"
        )


def main() -> int:
    """CLI entrypoint for offline benchmark re-grading."""
    parser = argparse.ArgumentParser(
        description="Re-grade saved NeuroRoute benchmark results without modifying originals."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to raw_results_*.json or a saved run directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="New output directory for regraded artifacts (must not already exist).",
    )
    parser.add_argument("--dataset", type=Path, default=_DEFAULT_DATASET)
    args = parser.parse_args()

    result = regrade_run(
        input_path=args.input,
        output_dir=args.output_dir,
        dataset_path=args.dataset,
    )
    _print_comparison(result["summary_payload"])
    print(f"\nWrote regraded outputs to: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
