"""Export completed benchmark run outputs as static JSON for the frontend dashboard.

Reuses metric functions from ``scripts.analyze_results`` without making any LLM
calls, running benchmarks, or modifying source benchmark/database files. Writes
``run_<run_tag>.json`` (refusing to overwrite an existing run file) and updates
``index.json`` without removing existing exported runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Optional

_BACKEND_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _BACKEND_DIR.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from scripts.analyze_results import (  # noqa: E402
    _DEFAULT_DATASET,
    _analyze_neuroroute,
    _excerpt,
    _extract_trace_metrics,
    _load_dataset_items,
    _open_sqlite_readonly,
    _resolve_single_glob,
    _summarize_group,
)

_DEFAULT_RUN_DIR = _BACKEND_DIR / "eval" / "results" / "tuning_v3"
_DEFAULT_DB_PATH = _REPO_ROOT / "data" / "tuning_v3.db"
_DEFAULT_OUT_DIR = _REPO_ROOT / "frontend" / "public" / "data"


def _resolve_git_commit(repo_root: Path) -> Optional[str]:
    """Return current HEAD commit hash when inside a Git worktree, else None."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if proc.returncode == 0:
            commit = proc.stdout.strip()
            return commit or None
    except OSError:
        return None
    return None


def _resolve_manifest(dataset_path: Optional[Path]) -> dict[str, Any]:
    """Load MANIFEST.json sitting next to dataset_path when present."""
    if dataset_path is None:
        return {}
    manifest_path = dataset_path.parent / "MANIFEST.json"
    if not manifest_path.exists():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _compute_file_sha256(path: Optional[Path]) -> Optional[str]:
    """Compute SHA-256 hex digest of an existing file without loading lines twice."""
    if path is None or not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _format_group_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Build dashboard pipeline/category metrics reusing analyze_results._summarize_group."""
    summary = _summarize_group(rows)
    infra_errors = sum(
        1
        for r in rows
        if r.get("error") or (r.get("trace_metrics") or {}).get("step_errors")
    )
    return {
        "n": summary["evaluated_queries"],
        "correct": summary["correct_answers"],
        "accuracy": summary["accuracy"],
        "wilson_low": summary["wilson_ci_95"][0],
        "wilson_high": summary["wilson_ci_95"][1],
        "latency_mean_ms": summary["mean_latency_ms"],
        "latency_median_ms": summary["median_latency_ms"],
        "latency_p95_ms": summary["p95_latency_ms"],
        "mean_input_tokens": summary["mean_input_tokens"],
        "mean_output_tokens": summary["mean_output_tokens"],
        "llm_calls_per_query": summary["mean_llm_calls"],
        "infra_errors": infra_errors,
        "cost_status": summary["cost_status"],
    }


def _build_plan_summary(trace: Optional[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build ordered plan/step execution summary from a trace dict."""
    if trace is None:
        return []
    plans = trace.get("plans") or []
    step_results = trace.get("step_results") or []

    # Index results by (plan_id, step_id) so each step displays its measured outcome.
    result_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for sr in step_results:
        result_by_key[(str(sr.get("plan_id", "")), str(sr.get("step_id", "")))] = sr

    ordered_plans: list[dict[str, Any]] = []
    for plan in plans:
        pid = str(plan.get("plan_id", ""))
        step_summaries: list[dict[str, Any]] = []
        for step in plan.get("steps") or []:
            sid = str(step.get("step_id", ""))
            sr = result_by_key.get((pid, sid), {})
            step_summaries.append(
                {
                    "step_id": sid,
                    "type": step.get("type"),
                    "component": step.get("component"),
                    "latency_ms": round(float(sr.get("latency_ms") or 0.0), 4),
                    "input_tokens": int(sr.get("input_tokens") or 0),
                    "output_tokens": int(sr.get("output_tokens") or 0),
                    "error": sr.get("error"),
                }
            )
        ordered_plans.append(
            {
                "version": int(plan.get("version") or 1),
                "router_name": plan.get("router_name"),
                "route_reason": plan.get("route_reason"),
                "steps": step_summaries,
            }
        )
    return ordered_plans


def _select_examples(
    nr_rows: list[dict[str, Any]],
    dataset_items: dict[str, dict[str, Any]],
    *,
    max_total: int = 12,
    per_category: int = 3,
) -> list[dict[str, Any]]:
    """Deterministically select up to 12 neuroroute_rules examples (<=3 per category)."""
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in sorted(nr_rows, key=lambda r: str(r.get("item_id", ""))):
        cat = str(row.get("category") or "unknown")
        by_cat.setdefault(cat, []).append(row)

    selected: list[dict[str, Any]] = []
    for cat in sorted(by_cat):
        if len(selected) >= max_total:
            break
        candidates = by_cat[cat]
        chosen_rows: list[tuple[str, dict[str, Any]]] = []
        chosen_ids: set[str] = set()

        def _pick(slot: str, pred: Any) -> None:
            if len(chosen_rows) >= per_category:
                return
            for cand in candidates:
                iid = str(cand.get("item_id", ""))
                if iid not in chosen_ids and pred(cand):
                    chosen_ids.add(iid)
                    chosen_rows.append((slot, cand))
                    return

        # Prefer one distinct example each for correct, incorrect, and escalated.
        _pick("correct", lambda r: bool(r.get("correctness")) and not (r.get("trace_metrics") or {}).get("escalated"))
        if not any(s == "correct" for s, _ in chosen_rows):
            _pick("correct", lambda r: bool(r.get("correctness")))

        _pick("incorrect", lambda r: not bool(r.get("correctness")) and not (r.get("trace_metrics") or {}).get("escalated"))
        if not any(s == "incorrect" for s, _ in chosen_rows):
            _pick("incorrect", lambda r: not bool(r.get("correctness")))

        _pick("escalated", lambda r: bool((r.get("trace_metrics") or {}).get("escalated")))

        # Top up remaining category slots deterministically so each category gets <= 3 items.
        while len(chosen_rows) < per_category:
            before = len(chosen_rows)
            _pick("additional", lambda _r: True)
            if len(chosen_rows) == before:
                break

        for slot, row in chosen_rows:
            if len(selected) >= max_total:
                break
            iid = str(row.get("item_id", ""))
            ds_item = dataset_items.get(iid)
            trace = row.get("trace")
            tm = row.get("trace_metrics") or {}
            conf_reports = [
                {
                    "score": cr.get("score"),
                    "decision": cr.get("decision"),
                    "reason": cr.get("reason"),
                }
                for cr in ((trace or {}).get("confidence_reports") or [])
            ]
            selected.append(
                {
                    "item_id": iid,
                    "category": cat,
                    "subtype": row.get("subtype"),
                    "selection_slot": slot,
                    "question": ds_item.get("question") if ds_item else ((trace or {}).get("query") or {}).get("text") or f"<{iid}>",
                    "answer_excerpt": _excerpt(row.get("generated_answer"), 300),
                    "correct": bool(row.get("correctness")),
                    "route_reason": tm.get("initial_route_reason") or "",
                    "plans": _build_plan_summary(trace),
                    "confidence_reports": conf_reports,
                    "escalation": {
                        "escalated": bool(tm.get("escalated", False)),
                        "escalation_count": int(tm.get("escalation_count") or 0),
                        "escalation_reasons": list(tm.get("escalation_reasons") or []),
                        "used_context_free_fallback": bool(tm.get("used_context_free_fallback", False)),
                    },
                }
            )
    return selected


def export_dashboard_run(
    *,
    run_dir: Path = _DEFAULT_RUN_DIR,
    db_path: Path = _DEFAULT_DB_PATH,
    out_dir: Path = _DEFAULT_OUT_DIR,
    label: str = "Tuning split (development)",
    dataset_path: Optional[Path] = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Export static run_<run_tag>.json and non-destructively update index.json."""
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    raw_path = _resolve_single_glob(run_dir, "raw_results_*.json")
    if raw_path is None:
        raise FileNotFoundError(f"No raw_results_*.json found in {run_dir}")
    summary_path = _resolve_single_glob(run_dir, "summary_*.json")

    raw_rows: list[dict[str, Any]] = json.loads(raw_path.read_text(encoding="utf-8"))
    summary_payload: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path is not None
        else {}
    )

    run_tag = str(summary_payload.get("run_tag") or run_dir.name).strip()
    out_dir.mkdir(parents=True, exist_ok=True)
    run_filename = f"run_{run_tag}.json"
    run_out_path = out_dir / run_filename
    if run_out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing exported run file: {run_out_path}")

    split = str(summary_payload.get("split") or (raw_rows[0].get("split") if raw_rows else "unknown"))
    resolved_dataset = dataset_path
    if resolved_dataset is None and summary_payload.get("dataset_path"):
        cand = Path(str(summary_payload["dataset_path"]))
        if cand.exists():
            resolved_dataset = cand
    if resolved_dataset is None and _DEFAULT_DATASET.exists():
        resolved_dataset = _DEFAULT_DATASET

    dataset_items = _load_dataset_items(resolved_dataset, split=split)
    manifest = _resolve_manifest(resolved_dataset)

    # Read SQLite traces read-only and join via (pipeline_name, query.text).
    trace_by_pipe_q: dict[tuple[str, str], dict[str, Any]] = {}
    conn = _open_sqlite_readonly(db_path)
    try:
        for pipe_name, trace_json in conn.execute(
            "SELECT pipeline_name, trace_json FROM traces"
        ).fetchall():
            trace = json.loads(trace_json)
            q_text = str((trace.get("query") or {}).get("text") or "")
            trace_by_pipe_q[(str(pipe_name), q_text)] = trace
    finally:
        conn.close()

    enriched_rows: list[dict[str, Any]] = []
    for row in raw_rows:
        iid = str(row.get("item_id", ""))
        pname = str(row.get("pipeline_name", ""))
        ds_item = dataset_items.get(iid)
        trace = None
        if ds_item is not None:
            trace = trace_by_pipe_q.get((pname, str(ds_item.get("question") or "")))
        enriched_rows.append(
            {
                **row,
                "trace": trace,
                "trace_metrics": _extract_trace_metrics(trace) if trace is not None else None,
            }
        )

    pipelines = list(summary_payload.get("pipelines") or [])
    for row in enriched_rows:
        pname = str(row.get("pipeline_name", ""))
        if pname and pname not in pipelines:
            pipelines.append(pname)

    # Extract sanitized model names per role only (never URLs, credentials, or API keys).
    providers_raw = summary_payload.get("providers") or {}
    models_by_role: dict[str, Optional[str]] = {}
    for role in sorted(providers_raw):
        info = providers_raw.get(role) or {}
        if isinstance(info, dict):
            models_by_role[str(role)] = info.get("model")

    non_empty_models = [str(m) for m in models_by_role.values() if m]
    same_model_all_roles = len(non_empty_models) > 0 and len(set(non_empty_models)) == 1

    llm_mock = bool(summary_payload.get("llm_mock", False))
    raw_exec_mode = str(summary_payload.get("execution_mode") or ("mock" if llm_mock else "live"))
    execution_mode = "mock" if (llm_mock or raw_exec_mode == "mock") else "live"

    resolved_label = label.strip()
    if execution_mode == "mock" and "mock" not in resolved_label.lower():
        resolved_label = f"{resolved_label} (mock)"

    dataset_sha256 = (
        manifest.get("benchmark_jsonl_sha256")
        or _compute_file_sha256(resolved_dataset)
    )
    git_commit = _resolve_git_commit(_REPO_ROOT) or manifest.get("git_commit_hash")

    pipeline_metrics: dict[str, Any] = {}
    category_metrics: dict[str, dict[str, Any]] = {}
    for pipe in pipelines:
        p_rows = [r for r in enriched_rows if r.get("pipeline_name") == pipe]
        pipeline_metrics[pipe] = _format_group_metrics(p_rows)

        cats = sorted({str(r.get("category") or "unknown") for r in p_rows})
        per_cat: dict[str, Any] = {}
        for cat in cats:
            c_rows = [r for r in p_rows if str(r.get("category") or "unknown") == cat]
            cat_entry = _format_group_metrics(c_rows)
            subtypes = sorted({str(r.get("subtype") or "none") for r in c_rows})
            cat_entry["by_subtype"] = {
                sub: _format_group_metrics(
                    [r for r in c_rows if str(r.get("subtype") or "none") == sub]
                )
                for sub in subtypes
            }
            per_cat[cat] = cat_entry
        category_metrics[pipe] = per_cat

    nr_rows = [r for r in enriched_rows if r.get("pipeline_name") == "neuroroute_rules"]
    nr_stats = _analyze_neuroroute(nr_rows)
    neuroroute_payload = {
        "evaluated_queries": nr_stats["evaluated_queries"],
        "route_distribution": nr_stats["final_route_distribution"],
        "initial_route_buckets": nr_stats["initial_route_buckets"],
        "probe_used_queries": nr_stats["probe_used_queries"],
        "probe_hits": nr_stats["probe_hits"],
        "probe_misses": nr_stats["probe_misses"],
        "retrieval_queries": nr_stats["retrieval_queries"],
        "tool_queries": nr_stats["tool_queries"],
        "escalation_rate": nr_stats["escalation_rate"],
        "escalated_queries": nr_stats["escalated_queries"],
        "escalation_reasons": nr_stats["escalation_reasons"],
        "context_free_fallback_queries": nr_stats["context_free_fallback_queries"],
        "verifier_status_counts": nr_stats["verifier_status_counts"],
        "high_risk_verify_skipped_no_evidence": nr_stats["high_risk_verify_skipped_no_evidence"],
        "confidence_mean_correct": nr_stats["confidence_correct"]["mean"],
        "confidence_mean_incorrect": nr_stats["confidence_incorrect"]["mean"],
        "final_answer_abstentions": nr_stats["final_answer_abstentions"],
    }

    examples = _select_examples(nr_rows, dataset_items, max_total=12, per_category=3)

    export_payload: dict[str, Any] = {
        "meta": {
            "run_tag": run_tag,
            "label": resolved_label,
            "split": split,
            "execution_mode": execution_mode,
            "date": summary_payload.get("date"),
            "git_commit": git_commit,
            "dataset_sha256": dataset_sha256,
            "models": models_by_role,
            "same_model_all_roles": same_model_all_roles,
            "llm_cache_enabled": bool(summary_payload.get("llm_cache_enabled", False)),
            "cost_status": "notional" if summary_payload.get("cost_available") else "unavailable",
            "cost_note": summary_payload.get("cost_note"),
            "notes": manifest.get("notes"),
        },
        "pipelines": pipeline_metrics,
        "categories": category_metrics,
        "neuroroute": neuroroute_payload,
        "examples": examples,
    }

    # Defensive guard: exported static JSON must never leak credentials or Authorization headers.
    serialized_run = json.dumps(export_payload, indent=2) + "\n"
    lowered = serialized_run.lower()
    if "api_key" in lowered or "bearer " in lowered:
        raise ValueError("Refusing export: detected potential credential token in payload.")

    # Non-destructively update index.json preserving all existing runs.
    index_path = out_dir / "index.json"
    existing_runs: list[dict[str, Any]] = []
    if index_path.exists():
        loaded_index = json.loads(index_path.read_text(encoding="utf-8"))
        if isinstance(loaded_index, dict) and isinstance(loaded_index.get("runs"), list):
            existing_runs = [
                entry
                for entry in loaded_index["runs"]
                if isinstance(entry, dict) and entry.get("run_tag") != run_tag
            ]

    new_index_entry = {
        "run_tag": run_tag,
        "label": resolved_label,
        "split": split,
        "execution_mode": execution_mode,
        "date": summary_payload.get("date"),
        "file": run_filename,
    }
    updated_runs = sorted(
        existing_runs + [new_index_entry],
        key=lambda e: str(e.get("run_tag") or ""),
    )
    index_payload = {"runs": updated_runs}

    run_out_path.write_text(serialized_run, encoding="utf-8")
    index_path.write_text(json.dumps(index_payload, indent=2) + "\n", encoding="utf-8")
    return run_out_path, index_path, export_payload


def main() -> int:
    """CLI entrypoint for exporting static dashboard JSON."""
    parser = argparse.ArgumentParser(
        description="Export completed NeuroRoute benchmark results to frontend static JSON."
    )
    parser.add_argument("--run-dir", type=Path, default=_DEFAULT_RUN_DIR)
    parser.add_argument("--db-path", type=Path, default=_DEFAULT_DB_PATH)
    parser.add_argument("--out-dir", type=Path, default=_DEFAULT_OUT_DIR)
    parser.add_argument("--label", type=str, default="Tuning split (development)")
    parser.add_argument("--dataset", type=Path, default=None)
    args = parser.parse_args()

    try:
        run_path, index_path, payload = export_dashboard_run(
            run_dir=args.run_dir,
            db_path=args.db_path,
            out_dir=args.out_dir,
            label=args.label,
            dataset_path=args.dataset,
        )
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"Export failed: {exc}", file=sys.stderr)
        return 1

    print(f"Exported run JSON: {run_path}")
    print(f"Updated index JSON: {index_path}")
    print(
        f"Run tag={payload['meta']['run_tag']} split={payload['meta']['split']} "
        f"mode={payload['meta']['execution_mode']} examples={len(payload['examples'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
