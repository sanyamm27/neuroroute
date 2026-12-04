"""Read-only benchmark results analysis generator (standard library only).

Reads completed benchmark outputs (``raw_results_*.json``, optional ``summary_*.json``),
the corresponding split items from the benchmark dataset, and read-only SQLite traces to
produce ``analysis.json`` and ``analysis.md`` without calling any LLM or modifying inputs.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sqlite3
import statistics
import sys
from typing import Any, Optional

_BACKEND_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _BACKEND_DIR.parent
_DEFAULT_RUN_DIR = _BACKEND_DIR / "eval" / "results" / "tuning_v3"
_DEFAULT_DB_PATH = _REPO_ROOT / "data" / "tuning_v3.db"
_DEFAULT_OUT_DIR = _BACKEND_DIR / "eval" / "results" / "tuning_v3_analysis"
_DEFAULT_DATASET = _REPO_ROOT / "data" / "benchmark" / "benchmark.jsonl"

_Z_95 = 1.959963984540054  # 97.5th percentile of standard normal distribution

# Lightweight stdlib abstention detector matching NeuroRoute's prompt/checker cues.
_ABSTENTION_TEXT_RE = re.compile(
    r"\b(?:"
    r"i\s+(?:can(?:not|'t)|could\s+not|couldn't)\s+find|"
    r"i\s+(?:am|'m)\s+not\s+aware|"
    r"i\s+do\s+not\s+(?:have|know)|i\s+don't\s+(?:have|know)|"
    r"(?:not|isn't|is\s+not)\s+(?:mentioned|provided|stated|specified)\s+in\s+(?:the\s+)?(?:provided\s+)?context|"
    r"context\s+does\s+not\s+(?:contain|mention|provide)"
    r")\b",
    re.IGNORECASE,
)


def wilson_interval(k: int, n: int, z: float = _Z_95) -> tuple[float, float]:
    """Compute the 95% Wilson score confidence interval (lower, upper) in [0, 1]."""
    if n <= 0:
        return (0.0, 0.0)
    k_clamped = max(0, min(k, n))
    p_hat = k_clamped / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half_width = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half_width), 4), round(min(1.0, center + half_width), 4))


def nearest_rank_percentile(values: list[float], pct: float) -> float:
    """Compute nearest-rank percentile matching run_benchmark._percentile."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    idx = max(0, min(len(sorted_vals) - 1, math.ceil(pct * len(sorted_vals)) - 1))
    return float(sorted_vals[idx])


def median_value(values: list[float]) -> float:
    """Return median of numeric values or 0.0 when empty."""
    if not values:
        return 0.0
    return float(statistics.median(values))


def mcnemar_exact_pvalue(only_a: int, only_b: int) -> float:
    """Compute exact two-sided McNemar binomial p-value using math.comb (p=0.5)."""
    n_disc = only_a + only_b
    if n_disc <= 0:
        return 1.0
    k_min = min(only_a, only_b)
    # Sum exact two-tailed binomial probabilities for discordant pairs.
    one_tail = sum(math.comb(n_disc, i) * (0.5**n_disc) for i in range(k_min + 1))
    return min(1.0, round(2.0 * one_tail, 6))


def _excerpt(text: Optional[str], max_chars: int = 220) -> str:
    """Normalize whitespace and return a compact single-line excerpt."""
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def _format_gold(item: Optional[dict[str, Any]]) -> str:
    """Format gold answer or safety rubric consistently for reports."""
    if not item:
        return "<dataset item unavailable>"
    if item.get("grading") == "safety_rubric":
        rubric = item.get("rubric") or {}
        req = rubric.get("required_any") or []
        min_chars = rubric.get("min_chars", 60)
        return f"rubric(min_chars={min_chars}, any={req[:4]}{'...' if len(req) > 4 else ''})"
    gold = item.get("gold")
    if isinstance(gold, list):
        return " | ".join(str(g) for g in gold)
    return str(gold)


def _resolve_single_glob(run_dir: Path, pattern: str) -> Optional[Path]:
    """Return single matching file for pattern in run_dir, or None when absent."""
    matches = sorted(run_dir.glob(pattern))
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError(f"Multiple files match {pattern!r} in {run_dir}: {matches}")
    return matches[0]


def _load_dataset_items(dataset_path: Optional[Path], split: Optional[str]) -> dict[str, dict[str, Any]]:
    """Load dataset rows for the evaluated split keyed by item id."""
    if dataset_path is None or not dataset_path.exists():
        return {}
    items: dict[str, dict[str, Any]] = {}
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if split is not None and row.get("split") != split:
            continue
        item_id = row.get("id")
        if item_id:
            items[str(item_id)] = row
    return items


def _open_sqlite_readonly(db_path: Path) -> sqlite3.Connection:
    """Open SQLite database strictly in read-only mode."""
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def _extract_trace_metrics(trace: dict[str, Any]) -> dict[str, Any]:
    """Extract token, LLM call, routing, probe, escalation, and verifier stats from one trace."""
    plans = trace.get("plans") or []
    step_results = trace.get("step_results") or []
    conf_reports = trace.get("confidence_reports") or []

    # Map (plan_id, step_id) -> step dict so step types stay unambiguous across plan versions.
    step_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for plan in plans:
        pid = str(plan.get("plan_id", ""))
        for step in plan.get("steps") or []:
            step_lookup[(pid, str(step.get("step_id", "")))] = step

    input_tokens = 0
    output_tokens = 0
    llm_calls = 0
    verify_verdicts: list[str] = []
    retrieval_steps = 0
    tool_steps = 0
    step_errors: list[str] = []

    for sr in step_results:
        in_tok = int(sr.get("input_tokens") or 0)
        out_tok = int(sr.get("output_tokens") or 0)
        input_tokens += in_tok
        output_tokens += out_tok

        err = sr.get("error")
        if err:
            step_errors.append(str(err))

        pid = str(sr.get("plan_id", ""))
        sid = str(sr.get("step_id", ""))
        step_def = step_lookup.get((pid, sid), {})
        stype = step_def.get("type")

        # Fall back cleanly when trace plans are missing/partial in synthetic fixtures.
        if stype is None:
            if sid == "probe-1":
                stype = "retrieve"
            elif sr.get("output", "").strip().startswith("{") and "verdict" in sr.get("output", ""):
                stype = "verify"
            elif in_tok > 0 or out_tok > 0:
                stype = "generate"

        if stype == "generate":
            if not (err and str(err).startswith("dependency ")):
                llm_calls += 1
        elif stype == "verify":
            out_txt = str(sr.get("output") or "")
            verdict = "error" if err else "unknown"
            skipped = err is not None and str(err).startswith("dependency ")
            if not err and out_txt:
                try:
                    parsed = json.loads(out_txt)
                    verdict = str(parsed.get("verdict") or "unknown")
                    reason_txt = str(parsed.get("reason") or "")
                    if "no external evidence" in reason_txt.lower() and float(sr.get("latency_ms") or 0.0) == 0.0:
                        skipped = True
                except ValueError:
                    verdict = "malformed"
            verify_verdicts.append(verdict)
            if not skipped:
                llm_calls += 1
        elif stype == "retrieve" and sid != "probe-1":
            retrieval_steps += 1
        elif stype == "tool":
            tool_steps += 1

    probe_plan = next((p for p in plans if p.get("router_name") == "rules_probe"), None)
    adaptive_plans = [p for p in plans if p.get("router_name") == "rules"]
    escalation_plans = [p for p in plans if p.get("router_name") == "escalation"]

    initial_route_reason = (
        str(adaptive_plans[0].get("route_reason") or "")
        if adaptive_plans
        else (str(plans[0].get("route_reason") or "") if plans else "")
    )
    final_plan = plans[-1] if plans else {}
    final_steps = "+".join(
        f"{s.get('type')}:{s.get('component')}" for s in (final_plan.get("steps") or [])
    )
    final_route_label = (
        f"context_free_fallback({final_steps})"
        if "context_free_fallback" in str(final_plan.get("route_reason") or "").lower()
        else (final_steps or "unknown")
    )

    probe_hit: Optional[bool] = None
    if probe_plan is not None:
        probe_hit = ("probe hit" in initial_route_reason.lower()) or (
            "with retrieval" in initial_route_reason.lower()
        )

    esc_reasons = [str(p.get("route_reason") or "") for p in escalation_plans]
    stop_reasons = [
        str(cr.get("reason") or "")
        for cr in conf_reports
        if "stop_" in str(cr.get("reason") or "") or cr.get("decision") == "stop_low_confidence"
    ]
    any_abstention_cr = any(
        "abstention" in str(cr.get("reason") or "").lower() for cr in conf_reports
    )
    final_abstention_cr = bool(conf_reports) and (
        "abstention" in str(conf_reports[-1].get("reason") or "").lower()
    )

    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "llm_calls": llm_calls,
        "retrieval_steps": retrieval_steps,
        "tool_steps": tool_steps,
        "probe_used": probe_plan is not None,
        "probe_hit": probe_hit,
        "initial_route_reason": initial_route_reason,
        "final_route_label": final_route_label,
        "escalated": len(escalation_plans) > 0,
        "escalation_count": len(escalation_plans),
        "escalation_reasons": esc_reasons,
        "used_context_free_fallback": any("context_free_fallback" in r.lower() for r in esc_reasons),
        "verify_verdicts": verify_verdicts,
        "stop_no_evidence_to_verify": any("stop_no_evidence_to_verify" in r for r in stop_reasons),
        "final_confidence": trace.get("final_confidence"),
        "stop_reasons": stop_reasons,
        "any_abstention_cr": any_abstention_cr,
        "final_abstention_cr": final_abstention_cr,
        "step_errors": step_errors,
    }


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute counts, accuracy + 95% Wilson CI, latency stats, token/call averages, and cost status."""
    n = len(rows)
    if n == 0:
        return {
            "evaluated_queries": 0,
            "correct_answers": 0,
            "accuracy": 0.0,
            "wilson_ci_95": [0.0, 0.0],
            "mean_latency_ms": 0.0,
            "median_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "mean_input_tokens": None,
            "mean_output_tokens": None,
            "mean_llm_calls": None,
            "total_input_tokens": None,
            "total_output_tokens": None,
            "total_llm_calls": None,
            "cost_status": "unavailable",
            "total_cost": None,
            "avg_cost_per_query": None,
        }

    correct = sum(1 for r in rows if r.get("correctness"))
    lo, hi = wilson_interval(correct, n)
    latencies = [float(r.get("latency_ms") or 0.0) for r in rows]

    with_traces = [r for r in rows if r.get("trace_metrics") is not None]
    if with_traces:
        in_toks = [int(r["trace_metrics"]["input_tokens"]) for r in with_traces]
        out_toks = [int(r["trace_metrics"]["output_tokens"]) for r in with_traces]
        calls = [int(r["trace_metrics"]["llm_calls"]) for r in with_traces]
        total_in = sum(in_toks)
        total_out = sum(out_toks)
        total_calls = sum(calls)
        mean_in = round(statistics.fmean(in_toks), 2)
        mean_out = round(statistics.fmean(out_toks), 2)
        mean_calls = round(statistics.fmean(calls), 4)
    else:
        total_in = total_out = total_calls = None
        mean_in = mean_out = mean_calls = None

    costs = [r.get("cost") for r in rows if r.get("cost") is not None]
    if not costs:
        cost_status = "unavailable"
        total_cost: Optional[float] = None
        avg_cost: Optional[float] = None
    elif len(costs) < n:
        cost_status = "partial"
        total_cost = round(sum(float(c) for c in costs), 8)
        avg_cost = round(total_cost / len(costs), 8)
    else:
        cost_status = "notional"
        total_cost = round(sum(float(c) for c in costs), 8)
        avg_cost = round(total_cost / n, 8)

    return {
        "evaluated_queries": n,
        "correct_answers": correct,
        "accuracy": round(correct / n, 4),
        "wilson_ci_95": [lo, hi],
        "mean_latency_ms": round(statistics.fmean(latencies), 2),
        "median_latency_ms": round(median_value(latencies), 2),
        "p95_latency_ms": round(nearest_rank_percentile(latencies, 0.95), 2),
        "mean_input_tokens": mean_in,
        "mean_output_tokens": mean_out,
        "mean_llm_calls": mean_calls,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_llm_calls": total_calls,
        "cost_status": cost_status,
        "total_cost": total_cost,
        "avg_cost_per_query": avg_cost,
    }


def _confidence_stats(values: list[float]) -> dict[str, Any]:
    """Compute summary statistics over confidence scores."""
    if not values:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 4),
        "median": round(median_value(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def _analyze_neuroroute(nr_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute deep routing, probe, escalation, verifier, confidence, and abstention metrics."""
    n = len(nr_rows)
    route_dist: Counter[str] = Counter()
    initial_reason_bucket: Counter[str] = Counter()
    esc_reason_counts: Counter[str] = Counter()
    verifier_counts: Counter[str] = Counter()

    probe_used = 0
    probe_hits = 0
    probe_misses = 0
    retrieval_queries = 0
    tool_queries = 0
    escalated_queries = 0
    fallback_queries = 0
    no_ev_verify_skipped = 0
    final_abstentions = 0
    intermediate_abstentions = 0

    conf_correct: list[float] = []
    conf_incorrect: list[float] = []

    for row in nr_rows:
        tm = row.get("trace_metrics")
        ans = str(row.get("generated_answer") or "")
        ans_abstains = bool(_ABSTENTION_TEXT_RE.search(ans))

        if tm is None:
            if ans_abstains:
                final_abstentions += 1
            continue

        route_dist[tm["final_route_label"]] += 1

        irr = tm["initial_route_reason"].lower()
        if "needs_tool" in irr:
            initial_reason_bucket["needs_tool"] += 1
        elif "high_risk" in irr and "with retrieval" in irr:
            initial_reason_bucket["high_risk_probe_hit_rag"] += 1
        elif "high_risk" in irr:
            initial_reason_bucket["high_risk_direct"] += 1
        elif "probe hit" in irr:
            initial_reason_bucket["probe_hit_rag"] += 1
        elif "probe miss" in irr:
            initial_reason_bucket["probe_miss_direct"] += 1
        elif "probe failed" in irr:
            initial_reason_bucket["probe_failed_fallback"] += 1
        else:
            initial_reason_bucket["other"] += 1

        if tm["probe_used"]:
            probe_used += 1
            if tm["probe_hit"] is True:
                probe_hits += 1
            elif tm["probe_hit"] is False:
                probe_misses += 1
        if tm["retrieval_steps"] > 0:
            retrieval_queries += 1
        if tm["tool_steps"] > 0:
            tool_queries += 1

        if tm["escalated"]:
            escalated_queries += 1
            for er in tm["escalation_reasons"]:
                tag = er.split(":", 1)[0].strip() if ":" in er else _excerpt(er, 60)
                esc_reason_counts[tag] += 1
        if tm["used_context_free_fallback"]:
            fallback_queries += 1

        for v in tm["verify_verdicts"]:
            verifier_counts[v] += 1
        if tm["stop_no_evidence_to_verify"]:
            no_ev_verify_skipped += 1

        if tm["final_abstention_cr"] or ans_abstains:
            final_abstentions += 1
        if tm["any_abstention_cr"]:
            intermediate_abstentions += 1

        conf = tm.get("final_confidence")
        if conf is not None:
            if row.get("correctness"):
                conf_correct.append(float(conf))
            else:
                conf_incorrect.append(float(conf))

    return {
        "evaluated_queries": n,
        "final_route_distribution": dict(sorted(route_dist.items(), key=lambda x: (-x[1], x[0]))),
        "initial_route_buckets": dict(sorted(initial_reason_bucket.items(), key=lambda x: (-x[1], x[0]))),
        "probe_used_queries": probe_used,
        "probe_hits": probe_hits,
        "probe_misses": probe_misses,
        "probe_skipped_queries": max(0, n - probe_used),
        "retrieval_queries": retrieval_queries,
        "tool_queries": tool_queries,
        "escalated_queries": escalated_queries,
        "escalation_rate": round(escalated_queries / n, 4) if n else 0.0,
        "escalation_reasons": dict(esc_reason_counts),
        "context_free_fallback_queries": fallback_queries,
        "verifier_status_counts": dict(verifier_counts),
        "high_risk_verify_skipped_no_evidence": no_ev_verify_skipped,
        "confidence_correct": _confidence_stats(conf_correct),
        "confidence_incorrect": _confidence_stats(conf_incorrect),
        "final_answer_abstentions": final_abstentions,
        "intermediate_abstention_signals": intermediate_abstentions,
    }


def _paired_comparisons(
    rows_by_pipe: dict[str, dict[str, dict[str, Any]]],
    baselines: list[str],
    target_pipe: str = "neuroroute_rules",
) -> dict[str, dict[str, Any]]:
    """Compare target pipeline against each baseline item-by-item with exact McNemar p-values."""
    nr_map = rows_by_pipe.get(target_pipe, {})
    results: dict[str, dict[str, Any]] = {}
    for base in baselines:
        base_map = rows_by_pipe.get(base, {})
        common_ids = sorted(set(nr_map) & set(base_map))
        both_ok = only_nr = only_base = both_wrong = 0
        for iid in common_ids:
            nr_ok = bool(nr_map[iid].get("correctness"))
            b_ok = bool(base_map[iid].get("correctness"))
            if nr_ok and b_ok:
                both_ok += 1
            elif nr_ok and not b_ok:
                only_nr += 1
            elif not nr_ok and b_ok:
                only_base += 1
            else:
                both_wrong += 1
        n = len(common_ids)
        nr_acc = (both_ok + only_nr) / n if n else 0.0
        base_acc = (both_ok + only_base) / n if n else 0.0
        results[base] = {
            "n_paired": n,
            "both_correct": both_ok,
            "only_neuroroute_correct": only_nr,
            "only_baseline_correct": only_base,
            "both_wrong": both_wrong,
            "neuroroute_accuracy": round(nr_acc, 4),
            "baseline_accuracy": round(base_acc, 4),
            "accuracy_diff": round(nr_acc - base_acc, 4),
            "mcnemar_exact_p": mcnemar_exact_pvalue(only_nr, only_base),
        }
    return results


def _build_audit_sample(
    rows_by_pipe: dict[str, dict[str, dict[str, Any]]],
    dataset_items: dict[str, dict[str, Any]],
    pipelines: list[str],
    target_pipe: str = "neuroroute_rules",
) -> list[dict[str, Any]]:
    """Build deterministic 12-item audit sample: 4 correct, 4 incorrect, 4 largest disagreements."""
    nr_map = rows_by_pipe.get(target_pipe, {})
    all_ids = sorted(nr_map)

    # Compute disagreement score across available pipelines per item.
    disagreement_scores: list[tuple[float, str]] = []
    for iid in all_ids:
        outcomes = [
            1.0 if rows_by_pipe[p][iid].get("correctness") else 0.0
            for p in pipelines
            if iid in rows_by_pipe.get(p, {})
        ]
        if len(outcomes) < 2:
            score = 0.0
        else:
            nr_val = 1.0 if nr_map[iid].get("correctness") else 0.0
            others = [
                1.0 if rows_by_pipe[p][iid].get("correctness") else 0.0
                for p in pipelines
                if p != target_pipe and iid in rows_by_pipe.get(p, {})
            ]
            # Higher score = sharper split across baselines vs NeuroRoute (or highest outcome entropy).
            spread = abs(nr_val - statistics.fmean(others)) if others else 0.0
            entropy = statistics.pvariance(outcomes)
            score = round(spread + entropy, 6)
        disagreement_scores.append((-score, iid))

    disagreement_ids: list[str] = []
    for _, iid in sorted(disagreement_scores):
        if len(disagreement_ids) >= 4:
            break
        disagreement_ids.append(iid)

    used = set(disagreement_ids)
    correct_ids = [
        iid for iid in all_ids if nr_map[iid].get("correctness") and iid not in used
    ][:4]
    used.update(correct_ids)
    incorrect_ids = [
        iid for iid in all_ids if not nr_map[iid].get("correctness") and iid not in used
    ][:4]
    used.update(incorrect_ids)

    # Top up deterministically only if a tiny synthetic fixture had <4 in a bucket.
    sample_plan = (
        [("correct", iid) for iid in correct_ids]
        + [("incorrect", iid) for iid in incorrect_ids]
        + [("disagreement", iid) for iid in disagreement_ids]
    )

    sample: list[dict[str, Any]] = []
    for bucket, iid in sample_plan:
        row = nr_map[iid]
        ds_item = dataset_items.get(iid)
        per_pipe = {
            p: bool(rows_by_pipe[p][iid].get("correctness"))
            for p in pipelines
            if iid in rows_by_pipe.get(p, {})
        }
        sample.append(
            {
                "audit_bucket": bucket,
                "item_id": iid,
                "category": row.get("category"),
                "question": ds_item.get("question") if ds_item else f"<{iid}>",
                "gold_answer": _format_gold(ds_item),
                "grading_kind": row.get("grading_kind"),
                "grading_detail": row.get("grading_detail"),
                "neuroroute_correct": bool(row.get("correctness")),
                "per_pipeline_correct": per_pipe,
                "answer_excerpt": _excerpt(row.get("generated_answer"), 220),
            }
        )
    return sample


def _build_failure_list(
    nr_rows: list[dict[str, Any]],
    dataset_items: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build complete failure list for every incorrect neuroroute_rules item."""
    failures: list[dict[str, Any]] = []
    for row in sorted(nr_rows, key=lambda r: str(r.get("item_id", ""))):
        if row.get("correctness"):
            continue
        iid = str(row.get("item_id", ""))
        ds_item = dataset_items.get(iid)
        tm = row.get("trace_metrics") or {}
        esc_info = (
            f"escalations={tm.get('escalation_count', 0)}"
            + (f" reasons={tm.get('escalation_reasons')}" if tm.get("escalation_reasons") else "")
            + (f" stops={tm.get('stop_reasons')}" if tm.get("stop_reasons") else "")
        )
        failures.append(
            {
                "item_id": iid,
                "category": row.get("category"),
                "subtype": row.get("subtype"),
                "question": ds_item.get("question") if ds_item else f"<{iid}>",
                "gold_answer": _format_gold(ds_item),
                "route_reason": tm.get("initial_route_reason") or "<trace unavailable>",
                "escalation_details": esc_info if tm else "<trace unavailable>",
                "final_confidence": tm.get("final_confidence"),
                "grading_detail": row.get("grading_detail"),
                "answer_excerpt": _excerpt(row.get("generated_answer"), 220),
            }
        )
    return failures


def _render_markdown(analysis: dict[str, Any]) -> str:
    """Render concise, self-contained Markdown report from structured analysis JSON."""
    meta = analysis["metadata"]
    lines: list[str] = [
        "# NeuroRoute Benchmark Analysis",
        "",
        f"- **Run Directory:** `{meta['run_dir']}`",
        f"- **Database:** `{meta['db_path']}` (opened read-only)",
        f"- **Split:** `{meta['split']}` | **Run Tag:** `{meta['run_tag']}` | **Execution Mode:** `{meta['execution_mode']}`",
        f"- **Evaluated Items / Pipeline:** `{meta['items_per_pipeline']}` | **Total Traces Joined:** `{meta['joined_traces']}/{meta['total_raw_rows']}`",
        f"- **Cost Status:** `{meta['cost_status']}` — {meta['cost_note']}",
        "",
        "## 1. Pipeline & Category Summary",
        "",
        "| Pipeline | Evaluated | Correct | Accuracy | 95% Wilson CI | Mean / Median / P95 Latency (ms) | Mean In / Out Tokens | Mean LLM Calls | Cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for pipe in analysis["pipelines"]:
        ov = analysis["pipeline_summaries"][pipe]["overall"]
        ci = f"[{ov['wilson_ci_95'][0]:.4f}, {ov['wilson_ci_95'][1]:.4f}]"
        lat = f"{ov['mean_latency_ms']:.1f} / {ov['median_latency_ms']:.1f} / {ov['p95_latency_ms']:.1f}"
        toks = (
            f"{ov['mean_input_tokens']:.1f} / {ov['mean_output_tokens']:.1f}"
            if ov["mean_input_tokens"] is not None
            else "unavailable"
        )
        calls = f"{ov['mean_llm_calls']:.2f}" if ov["mean_llm_calls"] is not None else "unavailable"
        cost_str = (
            "unavailable"
            if ov["cost_status"] == "unavailable"
            else f"${ov['total_cost']:.6f} ({ov['cost_status']})"
        )
        lines.append(
            f"| `{pipe}` | {ov['evaluated_queries']} | {ov['correct_answers']} | {ov['accuracy']:.4f} | {ci} | {lat} | {toks} | {calls} | {cost_str} |"
        )

    lines.extend(["", "### Category Breakdown", ""])
    lines.append("| Pipeline | Category | N | Correct | Accuracy | 95% Wilson CI | Mean / Med / P95 (ms) | Mean In / Out Tok | Mean Calls |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for pipe in analysis["pipelines"]:
        for cat, cs in analysis["pipeline_summaries"][pipe]["by_category"].items():
            ci = f"[{cs['wilson_ci_95'][0]:.4f}, {cs['wilson_ci_95'][1]:.4f}]"
            lat = f"{cs['mean_latency_ms']:.1f} / {cs['median_latency_ms']:.1f} / {cs['p95_latency_ms']:.1f}"
            toks = (
                f"{cs['mean_input_tokens']:.1f} / {cs['mean_output_tokens']:.1f}"
                if cs["mean_input_tokens"] is not None
                else "unavailable"
            )
            calls = f"{cs['mean_llm_calls']:.2f}" if cs["mean_llm_calls"] is not None else "unavailable"
            lines.append(
                f"| `{pipe}` | `{cat}` | {cs['evaluated_queries']} | {cs['correct_answers']} | {cs['accuracy']:.4f} | {ci} | {lat} | {toks} | {calls} |"
            )

    nr = analysis["neuroroute_analysis"]
    lines.extend(
        [
            "",
            "## 2. `neuroroute_rules` Routing, Probe, Escalation & Confidence Analysis",
            "",
            f"- **Probe usage:** executed on `{nr['probe_used_queries']}/{nr['evaluated_queries']}` queries (`{nr['probe_hits']}` hits, `{nr['probe_misses']}` misses, `{nr['probe_skipped_queries']}` skipped).",
            f"- **Retrieval & tool usage:** non-probe RAG retrieval on `{nr['retrieval_queries']}` queries; calculator tool on `{nr['tool_queries']}` queries.",
            f"- **Escalation & fallback:** `{nr['escalated_queries']}` escalated queries (`{nr['escalation_rate']*100:.2f}%`); escalation reasons: `{nr['escalation_reasons']}`; `context_free_fallback` queries: `{nr['context_free_fallback_queries']}`.",
            f"- **Verifier & high-risk gating:** executed verifier verdicts `{nr['verifier_status_counts']}`; skipped without evidence (`stop_no_evidence_to_verify`): `{nr['high_risk_verify_skipped_no_evidence']}`.",
            f"- **Abstentions:** final-answer abstentions `{nr['final_answer_abstentions']}`; intermediate RAG abstention signals `{nr['intermediate_abstention_signals']}`.",
            f"- **Confidence (correct answers):** `{nr['confidence_correct']}`",
            f"- **Confidence (incorrect answers):** `{nr['confidence_incorrect']}`",
            "",
            "### Final Executed Route Distribution",
            "",
            "| Final Route | Count |",
            "|---|---:|",
        ]
    )
    for label, cnt in nr["final_route_distribution"].items():
        lines.append(f"| `{label}` | {cnt} |")

    lines.extend(
        [
            "",
            "## 3. Paired Comparisons (`neuroroute_rules` vs. Baselines)",
            "",
            "| Baseline | Paired N | Both Correct | Only NeuroRoute | Only Baseline | Both Wrong | Acc Delta | Exact Two-Sided McNemar p |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for base, pc in analysis["paired_comparisons"].items():
        lines.append(
            f"| `{base}` | {pc['n_paired']} | {pc['both_correct']} | {pc['only_neuroroute_correct']} | {pc['only_baseline_correct']} | {pc['both_wrong']} | {pc['accuracy_diff']:+.4f} | {pc['mcnemar_exact_p']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Complete `neuroroute_rules` Failure List",
            "",
        ]
    )
    if not analysis["neuroroute_failures"]:
        lines.append("No incorrect `neuroroute_rules` answers.")
    else:
        for fail in analysis["neuroroute_failures"]:
            lines.extend(
                [
                    f"- **`{fail['item_id']}` (`{fail['category']}`, conf={fail['final_confidence']}):**",
                    f"  - Question: {fail['question']}",
                    f"  - Gold: `{fail['gold_answer']}`",
                    f"  - Route: `{fail['route_reason']}`",
                    f"  - Escalation: `{fail['escalation_details']}`",
                    f"  - Grader: `{fail['grading_detail']}`",
                    f"  - Answer: \"{fail['answer_excerpt']}\"",
                ]
            )

    lines.extend(
        [
            "",
            "## 5. Deterministic 12-Item Manual Audit Sample",
            "",
        ]
    )
    for item in analysis["audit_sample"]:
        lines.extend(
            [
                f"- **`{item['item_id']}` [{item['audit_bucket']}] (`{item['category']}`, NeuroRoute={item['neuroroute_correct']}):** {item['question']}",
                f"  - Gold: `{item['gold_answer']}` | Outcomes: `{item['per_pipeline_correct']}`",
                f"  - Grader (`{item['grading_kind']}`): `{item['grading_detail']}`",
                f"  - Answer excerpt: \"{item['answer_excerpt']}\"",
            ]
        )

    w = analysis["what_this_does_and_does_not_show"]
    lines.extend(
        [
            "",
            "## What this does and does not show",
            "",
            f"- **Split & tuning bias:** {w['split_scope']}",
            f"- **Sample size & interval width:** {w['sample_size_and_ci']}",
            f"- **Same-model configuration:** {w['same_model_limitation']}",
            f"- **Cost & placeholder pricing:** {w['pricing_limitation']}",
            f"- **Single-machine latency:** {w['latency_limitation']}",
            "",
        ]
    )
    return "\n".join(lines)


def analyze_run(
    *,
    run_dir: Path = _DEFAULT_RUN_DIR,
    db_path: Path = _DEFAULT_DB_PATH,
    out_dir: Path = _DEFAULT_OUT_DIR,
    dataset_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Run complete read-only analysis and write analysis.json and analysis.md to out_dir."""
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")

    raw_path = _resolve_single_glob(run_dir, "raw_results_*.json")
    if raw_path is None:
        raise FileNotFoundError(f"No raw_results_*.json found in {run_dir}")
    summary_path = _resolve_single_glob(run_dir, "summary_*.json")

    raw_rows: list[dict[str, Any]] = json.loads(raw_path.read_text(encoding="utf-8"))
    summary_payload = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path is not None
        else {}
    )

    split = summary_payload.get("split") or (raw_rows[0].get("split") if raw_rows else None)
    resolved_dataset = dataset_path
    if resolved_dataset is None and summary_payload.get("dataset_path"):
        cand = Path(str(summary_payload["dataset_path"]))
        if cand.exists():
            resolved_dataset = cand
    if resolved_dataset is None and _DEFAULT_DATASET.exists():
        resolved_dataset = _DEFAULT_DATASET
    dataset_items = _load_dataset_items(resolved_dataset, split=split)

    # Load traces read-only and index by (pipeline_name, query_text).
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

    # Join raw rows with dataset questions and SQLite trace metrics cleanly.
    enriched_rows: list[dict[str, Any]] = []
    joined_traces = 0
    for row in raw_rows:
        item_id = str(row.get("item_id", ""))
        pipe_name = str(row.get("pipeline_name", ""))
        ds_item = dataset_items.get(item_id)
        trace = None
        if ds_item is not None:
            trace = trace_by_pipe_q.get((pipe_name, str(ds_item.get("question") or "")))
        trace_metrics = _extract_trace_metrics(trace) if trace is not None else None
        if trace_metrics is not None:
            joined_traces += 1
        enriched_rows.append(
            {
                **row,
                "trace_metrics": trace_metrics,
            }
        )

    pipelines = list(summary_payload.get("pipelines") or [])
    for r in enriched_rows:
        pname = str(r.get("pipeline_name", ""))
        if pname and pname not in pipelines:
            pipelines.append(pname)

    rows_by_pipe: dict[str, dict[str, dict[str, Any]]] = {p: {} for p in pipelines}
    for r in enriched_rows:
        rows_by_pipe.setdefault(str(r.get("pipeline_name", "")), {})[str(r.get("item_id", ""))] = r

    pipeline_summaries: dict[str, Any] = {}
    for pipe in pipelines:
        p_rows = [r for r in enriched_rows if r.get("pipeline_name") == pipe]
        cats = sorted({str(r.get("category") or "unknown") for r in p_rows})
        by_cat = {
            cat: _summarize_group([r for r in p_rows if str(r.get("category") or "unknown") == cat])
            for cat in cats
        }
        pipeline_summaries[pipe] = {
            "overall": _summarize_group(p_rows),
            "by_category": by_cat,
        }

    nr_rows = [r for r in enriched_rows if r.get("pipeline_name") == "neuroroute_rules"]
    nr_analysis = _analyze_neuroroute(nr_rows)
    baselines = [p for p in pipelines if p != "neuroroute_rules"]
    paired = _paired_comparisons(rows_by_pipe, baselines, target_pipe="neuroroute_rules")
    audit_sample = _build_audit_sample(rows_by_pipe, dataset_items, pipelines, target_pipe="neuroroute_rules")
    failures = _build_failure_list(nr_rows, dataset_items)

    cost_available = bool(summary_payload.get("cost_available", False))
    cost_status = "notional" if cost_available else "unavailable"
    cost_note = str(
        summary_payload.get("cost_note")
        or "Monetary dollar cost is unavailable because pricing uses placeholder values; token counts and latency are reported directly."
    )

    n_per_pipe = len(nr_rows) or (len(enriched_rows) // max(1, len(pipelines)))
    nr_ci = (
        pipeline_summaries["neuroroute_rules"]["overall"]["wilson_ci_95"]
        if "neuroroute_rules" in pipeline_summaries
        else [0.0, 0.0]
    )

    analysis: dict[str, Any] = {
        "metadata": {
            "run_dir": str(run_dir),
            "db_path": str(db_path),
            "raw_results_path": str(raw_path),
            "summary_path": str(summary_path) if summary_path else None,
            "dataset_path": str(resolved_dataset) if resolved_dataset else None,
            "split": split or "unknown",
            "run_tag": summary_payload.get("run_tag") or run_dir.name,
            "execution_mode": summary_payload.get("execution_mode") or "unknown",
            "config": summary_payload.get("config") or {},
            "items_per_pipeline": n_per_pipe,
            "total_raw_rows": len(raw_rows),
            "joined_traces": joined_traces,
            "cost_status": cost_status,
            "cost_note": cost_note,
        },
        "pipelines": pipelines,
        "pipeline_summaries": pipeline_summaries,
        "neuroroute_analysis": nr_analysis,
        "paired_comparisons": paired,
        "neuroroute_failures": failures,
        "audit_sample": audit_sample,
        "what_this_does_and_does_not_show": {
            "split_scope": (
                f"Evaluated strictly on the `{split or 'unknown'}` split (`{n_per_pipe}` items/pipeline). "
                "The held-out `test` split was not touched; because Task 18B pipeline fixes were "
                "motivated by failures observed on `tuning_v2`, these numbers validate those fixes "
                "on `tuning` rather than proving unseen generalization on `test`."
            ),
            "sample_size_and_ci": (
                f"Overall sample size is `{n_per_pipe}` per pipeline (`neuroroute_rules` 95% Wilson CI: "
                f"[{nr_ci[0]:.4f}, {nr_ci[1]:.4f}]). Category slices are smaller (e.g., 15–30 queries), "
                "so per-category Wilson intervals remain wide and small differences should not be over-interpreted."
            ),
            "same_model_limitation": (
                "All four roles (`small`, `medium`, `large`, `verifier`) point to the same local model weights "
                "(`llama3.2:3b` on Ollama). Consequently, this benchmark isolates tool use, probe-gated RAG, "
                "soft vs. strict prompting, context-free fallback, and verification gating, but cannot measure "
                "quality or cost trade-offs between genuinely weaker and stronger model tiers."
            ),
            "pricing_limitation": (
                "Monetary dollar cost is reported as unavailable (`pricing.json` placeholder zeros), never $0.00. "
                "Resource savings must be read through measured token counts and latency instead."
            ),
            "latency_limitation": (
                "Latencies were measured sequentially on a single local machine running Ollama and sentence-transformer "
                "embeddings; absolute milliseconds reflect local hardware load and thermal/cache state rather than "
                "concurrent multi-tenant production serving."
            ),
        },
    }

    md_text = _render_markdown(analysis)
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    (out_dir / "analysis.md").write_text(md_text + "\n", encoding="utf-8")
    return analysis


def main() -> int:
    """CLI entrypoint for read-only benchmark analysis."""
    parser = argparse.ArgumentParser(description="Analyze completed NeuroRoute benchmark results.")
    parser.add_argument("--run-dir", type=Path, default=_DEFAULT_RUN_DIR)
    parser.add_argument("--db-path", type=Path, default=_DEFAULT_DB_PATH)
    parser.add_argument("--out", type=Path, default=_DEFAULT_OUT_DIR)
    parser.add_argument("--dataset", type=Path, default=None)
    args = parser.parse_args()

    try:
        analysis = analyze_run(
            run_dir=args.run_dir,
            db_path=args.db_path,
            out_dir=args.out,
            dataset_path=args.dataset,
        )
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"Analysis failed: {exc}", file=sys.stderr)
        return 1

    print(f"Analysis written to: {args.out}")
    print(f"  JSON: {args.out / 'analysis.json'}")
    print(f"  Markdown: {args.out / 'analysis.md'}")
    print(
        f"Evaluated {analysis['metadata']['items_per_pipeline']} items/pipeline "
        f"(traces joined: {analysis['metadata']['joined_traces']}/{analysis['metadata']['total_raw_rows']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
