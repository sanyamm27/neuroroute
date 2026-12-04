"""Offline tests for exporting static dashboard JSON results."""

import json
from pathlib import Path
import sqlite3
import sys

import pytest

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from scripts.export_dashboard_data import export_dashboard_run, main as export_main  # noqa: E402


def _make_synthetic_export_inputs(
    base: Path,
    *,
    run_tag: str = "synth_v1",
    execution_mode: str = "live",
    llm_mock: bool = False,
) -> tuple[Path, Path, Path]:
    """Create a minimal benchmark run, MANIFEST.json, and read-only SQLite DB."""
    run_dir = base / f"run_{run_tag}"
    run_dir.mkdir(parents=True)
    db_path = base / f"{run_tag}.db"
    ds_dir = base / "dataset"
    ds_dir.mkdir(parents=True)
    ds_path = ds_dir / "benchmark.jsonl"

    (ds_dir / "MANIFEST.json").write_text(
        json.dumps(
            {
                "benchmark_jsonl_sha256": "deadbeef1234",
                "git_commit_hash": "abc1234",
                "notes": "Synthetic manifest note",
            }
        ),
        encoding="utf-8",
    )

    items = [
        {
            "id": "dg-1",
            "category": "document_grounded",
            "subtype": None,
            "question": "Q doc 1?",
            "gold": ["ans1"],
            "grading": "contains_any",
            "rubric": None,
            "source": "squad_dev_v1.1",
            "meta": {},
            "split": "tuning",
        },
        {
            "id": "dg-2",
            "category": "document_grounded",
            "subtype": None,
            "question": "Q doc 2?",
            "gold": ["ans2"],
            "grading": "contains_any",
            "rubric": None,
            "source": "squad_dev_v1.1",
            "meta": {},
            "split": "tuning",
        },
        {
            "id": "dg-3",
            "category": "document_grounded",
            "subtype": None,
            "question": "Q doc 3?",
            "gold": ["ans3"],
            "grading": "contains_any",
            "rubric": None,
            "source": "squad_dev_v1.1",
            "meta": {},
            "split": "tuning",
        },
        {
            "id": "cd-1",
            "category": "calculation",
            "subtype": "calc_direct",
            "question": "What is 2 + 2?",
            "gold": 4,
            "grading": "numeric",
            "rubric": None,
            "source": "generated_template",
            "meta": {},
            "split": "tuning",
        },
        {
            "id": "cw-1",
            "category": "calculation",
            "subtype": "calc_word",
            "question": "If you have 3 apples and add 2, total?",
            "gold": 5,
            "grading": "numeric",
            "rubric": None,
            "source": "generated_template",
            "meta": {},
            "split": "tuning",
        },
    ]
    ds_path.write_text("\n".join(json.dumps(i) for i in items) + "\n", encoding="utf-8")

    raw_rows = []
    traces = []
    for item in items:
        iid = item["id"]
        is_err = iid == "dg-2"
        is_esc = iid == "dg-3"
        nr_ok = iid != "dg-2"
        ans = "Very long answer " + ("x" * 350) if iid == "dg-1" else ("wrong" if is_err else "ans")

        # Fixed baseline
        raw_rows.append(
            {
                "item_id": iid,
                "category": item["category"],
                "subtype": item["subtype"],
                "pipeline_name": "always_small",
                "split": "tuning",
                "generated_answer": "ans",
                "grading_kind": item["grading"],
                "correctness": True,
                "grading_detail": "ok",
                "latency_ms": 50.0,
                "cost": None,
                "cost_status": "unavailable_placeholder_pricing",
                "error": None,
            }
        )
        traces.append(
            (
                f"s-{iid}",
                "always_small",
                item["category"],
                0.7,
                0.0,
                50.0,
                1,
                "2026-12-04T00:00:00Z",
                json.dumps(
                    {
                        "pipeline_name": "always_small",
                        "query": {"query_id": f"s-{iid}", "text": item["question"]},
                        "plans": [{"plan_id": "p1", "version": 1, "router_name": "always_small", "steps": [{"step_id": "step-1", "type": "generate", "component": "small_llm"}]}],
                        "step_results": [{"step_id": "step-1", "plan_id": "p1", "output": "ans", "latency_ms": 50.0, "input_tokens": 10, "output_tokens": 5, "cost": 0.0, "error": None}],
                        "confidence_reports": [{"score": 0.7, "decision": "return", "reason": "ok"}],
                        "final_confidence": 0.7,
                    }
                ),
            )
        )

        # NeuroRoute
        raw_rows.append(
            {
                "item_id": iid,
                "category": item["category"],
                "subtype": item["subtype"],
                "pipeline_name": "neuroroute_rules",
                "split": "tuning",
                "generated_answer": ans,
                "grading_kind": item["grading"],
                "correctness": nr_ok,
                "grading_detail": "ok" if nr_ok else "miss",
                "latency_ms": 120.0,
                "cost": None,
                "cost_status": "unavailable_placeholder_pricing",
                "error": "Upstream timeout" if is_err else None,
            }
        )
        plans = [
            {"plan_id": "p1", "version": 1, "router_name": "rules", "route_reason": "test route", "steps": [{"step_id": "step-1", "type": "generate", "component": "medium_llm"}]}
        ]
        sres = [
            {"step_id": "step-1", "plan_id": "p1", "output": ans, "latency_ms": 100.0, "input_tokens": 30, "output_tokens": 12, "cost": 0.0, "error": "Upstream timeout" if is_err else None}
        ]
        if is_esc:
            plans.append(
                {"plan_id": "p2", "version": 2, "router_name": "escalation", "route_reason": "context_free_fallback: retry medium_llm", "steps": [{"step_id": "step-1", "type": "generate", "component": "medium_llm"}]}
            )
            sres.append(
                {"step_id": "step-1", "plan_id": "p2", "output": ans, "latency_ms": 20.0, "input_tokens": 15, "output_tokens": 5, "cost": 0.0, "error": None}
            )
        traces.append(
            (
                f"nr-{iid}",
                "neuroroute_rules",
                item["category"],
                0.8 if nr_ok else 0.2,
                0.0,
                120.0,
                1 if nr_ok else 0,
                "2026-12-04T00:00:00Z",
                json.dumps(
                    {
                        "pipeline_name": "neuroroute_rules",
                        "query": {"query_id": f"nr-{iid}", "text": item["question"]},
                        "plans": plans,
                        "step_results": sres,
                        "confidence_reports": [{"score": 0.8 if nr_ok else 0.2, "decision": "return", "reason": "ok"}],
                        "final_confidence": 0.8 if nr_ok else 0.2,
                    }
                ),
            )
        )

    (run_dir / f"raw_results_tuning_{run_tag}.json").write_text(
        json.dumps(raw_rows, indent=2), encoding="utf-8"
    )
    (run_dir / f"summary_tuning_{run_tag}.json").write_text(
        json.dumps(
            {
                "date": "2026-12-04T08:00:00+00:00",
                "split": "tuning",
                "run_tag": run_tag,
                "dataset_path": str(ds_path),
                "pipelines": ["always_small", "neuroroute_rules"],
                "execution_mode": execution_mode,
                "llm_mock": llm_mock,
                "llm_cache_enabled": False,
                "cost_available": False,
                "cost_note": "Placeholder pricing.",
                "providers": {
                    "small": {"model": "llama3.2:3b", "endpoint": "http://127.0.0.1:11434/v1", "api_key": "sk-secret-value-999", "api_key_set": True},
                    "medium": {"model": "llama3.2:3b", "endpoint": "http://127.0.0.1:11434/v1", "api_key": "Bearer secret-tok", "api_key_set": True},
                    "large": {"model": "llama3.2:3b", "api_key_set": True},
                    "verifier": {"model": "llama3.2:3b", "api_key_set": True},
                },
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


def test_export_schema_determinism_secrets_and_examples(tmp_path: Path) -> None:
    """Verify exported schema, subtype breakdown, deterministic bytes, examples, and secret scrubbing."""
    run_dir, db_path, ds_path = _make_synthetic_export_inputs(tmp_path)
    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"

    run_a, idx_a, payload = export_dashboard_run(
        run_dir=run_dir, db_path=db_path, out_dir=out_a, label="Live dev run", dataset_path=ds_path
    )
    run_b, idx_b, _ = export_dashboard_run(
        run_dir=run_dir, db_path=db_path, out_dir=out_b, label="Live dev run", dataset_path=ds_path
    )

    # Identical inputs produce byte-for-byte identical outputs.
    assert run_a.read_text(encoding="utf-8") == run_b.read_text(encoding="utf-8")
    assert idx_a.read_text(encoding="utf-8") == idx_b.read_text(encoding="utf-8")

    # Meta schema & role model summary.
    meta = payload["meta"]
    assert meta["run_tag"] == "synth_v1"
    assert meta["label"] == "Live dev run"
    assert meta["execution_mode"] == "live"
    assert meta["dataset_sha256"] == "deadbeef1234"
    assert meta["notes"] == "Synthetic manifest note"
    assert meta["same_model_all_roles"] is True
    assert meta["models"] == {
        "large": "llama3.2:3b",
        "medium": "llama3.2:3b",
        "small": "llama3.2:3b",
        "verifier": "llama3.2:3b",
    }

    # Pipelines & categories (with subtype breakdown).
    nr_p = payload["pipelines"]["neuroroute_rules"]
    assert nr_p["n"] == 5 and nr_p["correct"] == 4 and nr_p["infra_errors"] == 1
    calc_sub = payload["categories"]["neuroroute_rules"]["calculation"]["by_subtype"]
    assert set(calc_sub) == {"calc_direct", "calc_word"}
    assert calc_sub["calc_direct"]["n"] == 1

    # NeuroRoute stats & bounded examples (<=3/category, 300-char excerpt, correct/incorrect/escalated).
    assert payload["neuroroute"]["escalated_queries"] == 1
    examples = payload["examples"]
    assert len(examples) <= 12
    doc_ex = [ex for ex in examples if ex["category"] == "document_grounded"]
    assert {ex["selection_slot"] for ex in doc_ex} == {"correct", "incorrect", "escalated"}
    assert all(len(ex["answer_excerpt"]) <= 300 for ex in examples)
    assert all(ex["plans"] and "latency_ms" in ex["plans"][0]["steps"][0] for ex in examples)

    # No credentials, endpoints, or Bearer strings leak anywhere.
    raw_text = run_a.read_text(encoding="utf-8")
    assert "api_key" not in raw_text.lower()
    assert "Bearer" not in raw_text
    assert "sk-secret-value-999" not in raw_text
    assert "127.0.0.1" not in raw_text


def test_export_index_preserves_existing_runs_and_mock_labelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Index updates preserve existing runs, prevent overwrites, and label mock runs clearly."""
    out_dir = tmp_path / "public_data"

    run1_dir, db1, ds1 = _make_synthetic_export_inputs(tmp_path / "one", run_tag="alpha_run", execution_mode="live", llm_mock=False)
    run2_dir, db2, ds2 = _make_synthetic_export_inputs(tmp_path / "two", run_tag="beta_run", execution_mode="mock", llm_mock=True)

    r1_path, idx_path, _ = export_dashboard_run(
        run_dir=run1_dir, db_path=db1, out_dir=out_dir, label="First Run", dataset_path=ds1
    )
    r2_path, _, p2 = export_dashboard_run(
        run_dir=run2_dir, db_path=db2, out_dir=out_dir, label="Second Run", dataset_path=ds2
    )

    assert p2["meta"]["execution_mode"] == "mock"
    assert "mock" in p2["meta"]["label"].lower()

    assert r1_path.exists() and r2_path.exists()
    index_data = json.loads(idx_path.read_text(encoding="utf-8"))
    assert [r["run_tag"] for r in index_data["runs"]] == ["alpha_run", "beta_run"]
    assert index_data["runs"][1]["label"] == "Second Run (mock)"

    # Refusing overwrite leaves existing files intact.
    with pytest.raises(FileExistsError):
        export_dashboard_run(
            run_dir=run1_dir, db_path=db1, out_dir=out_dir, label="Overwrite Attempt", dataset_path=ds1
        )
    monkeypatch.setattr(
        sys,
        "argv",
        ["export_dashboard_data.py", "--run-dir", str(run1_dir), "--db-path", str(db1), "--out-dir", str(out_dir), "--label", "Retry"],
    )
    assert export_main() == 1
