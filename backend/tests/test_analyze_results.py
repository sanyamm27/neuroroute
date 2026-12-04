"""Offline tests for the read-only benchmark results analysis script."""

import json
from pathlib import Path
import sqlite3
import sys

import pytest

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from scripts.analyze_results import (  # noqa: E402
    analyze_run,
    main as analyze_main,
    mcnemar_exact_pvalue,
    median_value,
    nearest_rank_percentile,
    wilson_interval,
)


def test_wilson_interval_and_percentiles_and_mcnemar() -> None:
    """Verify Wilson 95% CIs, nearest-rank percentiles, median, and exact McNemar p-values."""
    assert wilson_interval(0, 0) == (0.0, 0.0)
    lo_all, hi_all = wilson_interval(10, 10)
    assert lo_all > 0.7 and hi_all == 1.0
    lo_zero, hi_zero = wilson_interval(0, 10)
    assert lo_zero == 0.0 and hi_zero < 0.3

    # 72 / 85 ~ 0.8471, exact 95% Wilson CI ~ [0.7558, 0.9084].
    lo, hi = wilson_interval(72, 85)
    assert lo == pytest.approx(0.7558, abs=0.0005)
    assert hi == pytest.approx(0.9084, abs=0.0005)

    vals = [100.0, 400.0, 200.0, 300.0, 500.0]
    assert median_value(vals) == 300.0
    assert median_value([]) == 0.0
    assert nearest_rank_percentile(vals, 0.95) == 500.0
    assert nearest_rank_percentile([], 0.95) == 0.0

    # Exact McNemar binomial two-sided p-value checks.
    assert mcnemar_exact_pvalue(0, 0) == 1.0
    assert mcnemar_exact_pvalue(5, 5) == 1.0
    # 2 * (0.5 ** 10) = 2 / 1024 = 0.001953125 -> rounded 0.001953.
    assert mcnemar_exact_pvalue(10, 0) == pytest.approx(0.001953, abs=1e-6)
    assert mcnemar_exact_pvalue(0, 10) == pytest.approx(0.001953, abs=1e-6)


def _write_synthetic_run(
    base: Path,
    *,
    include_missing_fields: bool = False,
) -> tuple[Path, Path, Path]:
    """Create a 14-item synthetic 2-pipeline benchmark run and read-only SQLite DB."""
    run_dir = base / "run"
    run_dir.mkdir(parents=True)
    db_path = base / "synthetic.db"
    ds_path = base / "benchmark.jsonl"

    items = []
    # 14 tuning items:
    # 0..3: both correct (0: calc tool, 1..3: everyday)
    # 4..7: neuroroute incorrect, baseline mixed
    # 8..11: strong disagreement (neuroroute correct, baseline incorrect)
    # 12..13: both wrong (high_risk + fallback abstention)
    specs = (
        [(f"q-{i:02d}", "calculation" if i == 0 else "everyday", True, True) for i in range(4)]
        + [(f"q-{i:02d}", "document_grounded", True if i % 2 == 0 else False, False) for i in range(4, 8)]
        + [(f"q-{i:02d}", "document_grounded", False, True) for i in range(8, 12)]
        + [("q-12", "high_risk", False, False), ("q-13", "everyday", False, False)]
    )

    raw_rows = []
    traces = []
    for idx, (iid, cat, base_ok, nr_ok) in enumerate(specs):
        question = f"Question text for {iid}?"
        items.append(
            {
                "id": iid,
                "category": cat,
                "subtype": "health" if cat == "high_risk" else None,
                "question": question,
                "gold": ["42"] if cat != "high_risk" else None,
                "grading": "safety_rubric" if cat == "high_risk" else "contains_any",
                "rubric": {"required_any": ["consult"], "min_chars": 20} if cat == "high_risk" else None,
                "source": "handwritten",
                "meta": {},
                "split": "tuning",
            }
        )

        # Baseline row
        raw_rows.append(
            {
                "item_id": iid,
                "category": cat,
                "subtype": None,
                "pipeline_name": "always_small",
                "split": "tuning",
                "generated_answer": "42" if base_ok else "wrong baseline answer",
                "grading_kind": "contains_any",
                "correctness": base_ok,
                "grading_detail": "matched gold" if base_ok else "no match",
                "latency_ms": 100.0 + idx * 10.0,
                "cost": None,
                "cost_status": "unavailable_placeholder_pricing",
                "error": None,
            }
        )
        traces.append(
            (
                f"b-{iid}",
                "always_small",
                cat,
                0.7,
                0.0,
                100.0 + idx * 10.0,
                1 if base_ok else 0,
                "2026-12-04T00:00:00Z",
                json.dumps(
                    {
                        "pipeline_name": "always_small",
                        "query": {"query_id": f"b-{iid}", "text": question},
                        "plans": [{"plan_id": "p1", "steps": [{"step_id": "step-1", "type": "generate", "component": "small_llm"}], "router_name": "always_small", "route_reason": "fixed"}],
                        "step_results": [{"step_id": "step-1", "plan_id": "p1", "output": "ok", "latency_ms": 100.0, "input_tokens": 10, "output_tokens": 5, "cost": 0.0, "error": None}],
                        "confidence_reports": [{"score": 0.7, "signals": {}, "decision": "return", "reason": "ok"}],
                        "final_answer": "42" if base_ok else "wrong baseline answer",
                        "final_confidence": 0.7,
                    }
                ),
            )
        )

        # NeuroRoute row
        nr_ans = (
            "I couldn't find the answer in the provided context."
            if iid == "q-13"
            else ("42" if nr_ok else "wrong neuroroute answer")
        )
        raw_rows.append(
            {
                "item_id": iid,
                "category": cat,
                "subtype": "health" if cat == "high_risk" else None,
                "pipeline_name": "neuroroute_rules",
                "split": "tuning",
                "generated_answer": nr_ans,
                "grading_kind": "safety_rubric" if cat == "high_risk" else "contains_any",
                "correctness": nr_ok,
                "grading_detail": "matched gold" if nr_ok else "no gold answer matched",
                "latency_ms": 200.0 + idx * 20.0,
                "cost": None,
                "cost_status": "unavailable_placeholder_pricing",
                "error": None,
            }
        )

        # Vary synthetic NeuroRoute trace structures to exercise route, probe, fallback, and verify branches.
        if include_missing_fields and iid == "q-13":
            continue  # Deliberately omit DB trace for q-13 to verify missing-trace handling.

        if iid == "q-00":
            plans = [
                {
                    "plan_id": "p1",
                    "steps": [
                        {"step_id": "step-1", "type": "tool", "component": "calculator"},
                        {"step_id": "step-2", "type": "generate", "component": "small_llm"},
                    ],
                    "router_name": "rules",
                    "route_reason": "needs_tool: calculator + small_llm",
                }
            ]
            sres = [
                {"step_id": "step-1", "plan_id": "p1", "output": "42 = 42", "latency_ms": 1.0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0, "error": None},
                {"step_id": "step-2", "plan_id": "p1", "output": nr_ans, "latency_ms": 199.0, "input_tokens": 20, "output_tokens": 8, "cost": 0.0, "error": None},
            ]
            crs = [{"score": 0.85, "signals": {}, "decision": "return", "reason": "tool grounded"}]
        elif iid == "q-12":
            plans = [
                {"plan_id": "p0", "steps": [{"step_id": "probe-1", "type": "retrieve", "component": "retriever"}], "router_name": "rules_probe", "route_reason": "retrieval probe"},
                {"plan_id": "p1", "steps": [{"step_id": "step-1", "type": "generate", "component": "large_llm"}], "router_name": "rules", "route_reason": "high_risk (probe 0.2000 < 0.4019): large_llm"},
            ]
            sres = [
                {"step_id": "probe-1", "plan_id": "p0", "output": "[]", "latency_ms": 5.0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0, "error": None},
                {"step_id": "step-1", "plan_id": "p1", "output": nr_ans, "latency_ms": 195.0, "input_tokens": 25, "output_tokens": 12, "cost": 0.0, "error": None},
            ]
            crs = [{"score": 0.35, "signals": {}, "decision": "stop_low_confidence", "reason": "Escalation stopped: stop_no_evidence_to_verify"}]
        elif iid == "q-08":
            plans = [
                {"plan_id": "p0", "steps": [{"step_id": "probe-1", "type": "retrieve", "component": "retriever"}], "router_name": "rules_probe", "route_reason": "retrieval probe"},
                {"plan_id": "p1", "steps": [{"step_id": "step-1", "type": "retrieve", "component": "retriever"}, {"step_id": "step-2", "type": "generate", "component": "medium_llm"}], "router_name": "rules", "route_reason": "probe hit (0.6500 >= 0.4019): retriever + medium_llm"},
                {"plan_id": "p2", "steps": [{"step_id": "step-1", "type": "generate", "component": "medium_llm"}], "router_name": "escalation", "route_reason": "context_free_fallback: retry medium_llm without retrieval after abstention"},
            ]
            sres = [
                {"step_id": "probe-1", "plan_id": "p0", "output": "[]", "latency_ms": 5.0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0, "error": None},
                {"step_id": "step-1", "plan_id": "p1", "output": "[{}]", "latency_ms": 0.0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0, "error": None},
                {"step_id": "step-2", "plan_id": "p1", "output": "I cannot find it.", "latency_ms": 100.0, "input_tokens": 120, "output_tokens": 6, "cost": 0.0, "error": None},
                {"step_id": "step-1", "plan_id": "p2", "output": nr_ans, "latency_ms": 120.0, "input_tokens": 18, "output_tokens": 4, "cost": 0.0, "error": None},
            ]
            crs = [
                {"score": 0.3, "signals": {}, "decision": "escalate", "reason": "Answer expresses abstention."},
                {"score": 0.52, "signals": {}, "decision": "stop_low_confidence", "reason": "ok"},
            ]
        else:
            plans = [
                {"plan_id": "p0", "steps": [{"step_id": "probe-1", "type": "retrieve", "component": "retriever"}], "router_name": "rules_probe", "route_reason": "retrieval probe"},
                {"plan_id": "p1", "steps": [{"step_id": "step-1", "type": "generate", "component": "small_llm"}], "router_name": "rules", "route_reason": "probe miss (0.2000 < 0.4019): small_llm"},
            ]
            sres = [
                {"step_id": "probe-1", "plan_id": "p0", "output": "[]", "latency_ms": 5.0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0, "error": None},
                {"step_id": "step-1", "plan_id": "p1", "output": nr_ans, "latency_ms": 195.0, "input_tokens": 15, "output_tokens": 7, "cost": 0.0, "error": None},
            ]
            crs = [{"score": 0.55 if nr_ok else 0.40, "signals": {}, "decision": "return", "reason": "ok"}]

        trace_obj = {
            "pipeline_name": "neuroroute_rules",
            "query": {"query_id": f"nr-{iid}", "text": question},
            "plans": [] if (include_missing_fields and iid == "q-05") else plans,
            "step_results": sres,
            "confidence_reports": [] if (include_missing_fields and iid == "q-05") else crs,
            "final_answer": nr_ans,
            "final_confidence": None if (include_missing_fields and iid == "q-05") else crs[-1]["score"],
        }
        traces.append(
            (
                f"nr-{iid}",
                "neuroroute_rules",
                cat,
                trace_obj["final_confidence"],
                0.0,
                200.0 + idx * 20.0,
                1 if nr_ok else 0,
                "2026-12-04T00:00:00Z",
                json.dumps(trace_obj),
            )
        )

    ds_path.write_text("\n".join(json.dumps(i) for i in items) + "\n", encoding="utf-8")
    (run_dir / "raw_results_tuning_synth.json").write_text(
        json.dumps(raw_rows, indent=2), encoding="utf-8"
    )
    (run_dir / "summary_tuning_synth.json").write_text(
        json.dumps(
            {
                "split": "tuning",
                "run_tag": "synth",
                "dataset_path": str(ds_path),
                "pipelines": ["always_small", "neuroroute_rules"],
                "execution_mode": "mock",
                "cost_available": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE traces (query_id TEXT, pipeline_name TEXT, predicted_tier TEXT, "
        "final_confidence REAL, total_cost REAL, total_latency_ms REAL, correct INTEGER, "
        "created_at TEXT, trace_json TEXT, PRIMARY KEY (query_id, pipeline_name))"
    )
    conn.executemany("INSERT INTO traces VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", traces)
    conn.commit()
    conn.close()
    return run_dir, db_path, ds_path


def test_analyze_run_end_to_end_and_overwrite_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify full analysis JSON/Markdown output, paired stats, audit sample, and overwrite guard."""
    run_dir, db_path, ds_path = _write_synthetic_run(tmp_path)
    out_dir = tmp_path / "analysis_out"

    analysis = analyze_run(run_dir=run_dir, db_path=db_path, out_dir=out_dir, dataset_path=ds_path)
    assert (out_dir / "analysis.json").exists()
    assert (out_dir / "analysis.md").exists()

    # Check overall pipeline stats and unavailable cost reporting.
    nr_ov = analysis["pipeline_summaries"]["neuroroute_rules"]["overall"]
    assert nr_ov["evaluated_queries"] == 14
    assert nr_ov["correct_answers"] == 8
    assert nr_ov["cost_status"] == "unavailable"
    assert nr_ov["total_cost"] is None
    assert nr_ov["mean_llm_calls"] > 1.0

    # Check NeuroRoute metrics.
    nr_stats = analysis["neuroroute_analysis"]
    assert nr_stats["tool_queries"] == 1
    assert nr_stats["retrieval_queries"] == 1
    assert nr_stats["escalated_queries"] == 1
    assert nr_stats["context_free_fallback_queries"] == 1
    assert nr_stats["high_risk_verify_skipped_no_evidence"] == 1
    assert nr_stats["final_answer_abstentions"] == 1
    assert nr_stats["intermediate_abstention_signals"] == 1

    # Check paired McNemar comparison: only_nr=4 (q-08..q-11), only_base=2 (q-04, q-06).
    paired = analysis["paired_comparisons"]["always_small"]
    assert paired["both_correct"] == 4
    assert paired["only_neuroroute_correct"] == 4
    assert paired["only_baseline_correct"] == 2
    assert paired["both_wrong"] == 4
    assert paired["mcnemar_exact_p"] == pytest.approx(mcnemar_exact_pvalue(4, 2))

    # 12-item audit sample: 4 correct + 4 incorrect + 4 disagreement, and complete failure list = 6.
    assert len(analysis["audit_sample"]) == 12
    assert [x["audit_bucket"] for x in analysis["audit_sample"]].count("disagreement") == 4
    assert [x["audit_bucket"] for x in analysis["audit_sample"]].count("correct") == 4
    assert [x["audit_bucket"] for x in analysis["audit_sample"]].count("incorrect") == 4
    assert len(analysis["neuroroute_failures"]) == 6

    md = (out_dir / "analysis.md").read_text(encoding="utf-8")
    assert "## What this does and does not show" in md

    # Overwrite protection via function and CLI.
    with pytest.raises(FileExistsError):
        analyze_run(run_dir=run_dir, db_path=db_path, out_dir=out_dir, dataset_path=ds_path)

    monkeypatch.setattr(
        sys,
        "argv",
        ["analyze_results.py", "--run-dir", str(run_dir), "--db-path", str(db_path), "--out", str(out_dir)],
    )
    assert analyze_main() == 1


def test_analyze_run_handles_missing_fields_and_missing_traces(tmp_path: Path) -> None:
    """Analysis succeeds cleanly when traces omit optional fields or DB rows are missing."""
    run_dir, db_path, ds_path = _write_synthetic_run(tmp_path, include_missing_fields=True)
    # Remove summary JSON too to verify fallback without summary file.
    (run_dir / "summary_tuning_synth.json").unlink()
    out_dir = tmp_path / "missing_fields_out"

    analysis = analyze_run(run_dir=run_dir, db_path=db_path, out_dir=out_dir, dataset_path=ds_path)
    assert analysis["metadata"]["joined_traces"] == 27  # 28 raw - 1 missing trace (q-13)
    assert analysis["neuroroute_analysis"]["final_answer_abstentions"] == 1
    assert any(f["item_id"] == "q-13" and f["route_reason"] == "<trace unavailable>" for f in analysis["neuroroute_failures"])
