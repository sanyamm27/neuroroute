# Task Checklist

| ID | Task | Owner | Status |
|----|------|-------|--------|
| Task 1 | Scaffold repository structure, backend health endpoint, frontend placeholder, and shared docs | Solo Dev / Antigravity | done |
| Task 2 | Define Pydantic data contracts in `schemas.py` and SQLite telemetry schema | Solo Dev / Antigravity | done |
| Task 3 | Provider-agnostic `llm` client wrapper, notional pricing table, and smoke script | Solo Dev / Antigravity | done |
| Task 4 | Implement `gateway`, `POST /query` endpoint, and `always_small` / `always_large` fixed baselines | Solo Dev / Antigravity | done |
| Task 5 | Implement `retrieval` index, corpus download/build scripts, and retrieval recall evaluation | Solo Dev / Antigravity | done |
| Task 6 | Add `retrieve` step support to `executor` plus `fixed_rag` baseline | Solo Dev / Antigravity | done |
| Task 7 | Implement calculator tool and `tool` step support | Solo Dev / Antigravity | done |
| Task 8 | Implement complexity `estimator` | Solo Dev / Antigravity | done |
| Task 9 | Implement rules-based `router`, retrieval probe, and `neuroroute_rules` pipeline | Solo Dev / Antigravity | done |
| Task 10 | Build benchmark dataset, grading module, and deterministic stratified splits | Solo Dev / Antigravity | done |
| Task 11 | Implement benchmark runner and LLM client hardening (retries, backoff, response cache) | Solo Dev / Antigravity | done |
| Task 12 | Implement `confidence` checker and verifier step | Solo Dev / Antigravity | done |
| Task 13 | Implement `escalation` controller | Solo Dev / Antigravity | done |
| Task 14 | Run baselines vs NeuroRoute on benchmark and train learned router | Solo Dev / Antigravity | in_progress (benchmark complete; learned router deferred) |
| Task 15 | Build frontend Playground, Compare mode, Dashboard, and Trace viewer | Solo Dev / Antigravity | done (delivered via Tasks 20–22A) |
| Task 16A | Capability-aware escalation (skip same-model pseudo-upgrades) | Solo Dev / Antigravity | done |
| Task 16A.13 | Full read-only failure analysis of 85-item `tuning_v2` benchmark | Solo Dev / Antigravity | done |
| Task 18A | Fix confirmed grader false negatives, add `regrade_run.py`, re-grade `tuning_v2` identically, and freeze grader | Solo Dev / Antigravity | done |
| Task 18B | Implement evidence-based pipeline Fixes 1–5 and prepare `run_tuning_v3.bat` | Solo Dev / Antigravity | done |
| Task 17 | Build read-only benchmark analysis script (`analyze_results.py`), analyze `tuning_v3`, and add offline tests | Solo Dev / Antigravity | done |
| Task 19 | Export static benchmark JSON (`export_dashboard_data.py`, `frontend/public/data/`) for frontend dashboard | Solo Dev / Antigravity | done |
| Task 20 | Build frontend foundation (navigation, backend status, HonestyBanner) and Playground page (Live + Recorded Mode) | Solo Dev / Antigravity | done |
| Task 21 | Build Compare page (sequential 4-pipeline comparison) and Benchmark Dashboard page (Recharts + static run JSON) | Solo Dev / Antigravity | done |
| Task 22 | Build Traces page, About page, responsive polish (light/dark theme, error boundary, skeletons, bundle split), and `frontend/README.md` | Solo Dev / Antigravity | done |
| Task 22A | Verify full-stack runtime behavior across all 5 frontend pages, live Ollama request, offline error handling, and mobile layout | Solo Dev / Antigravity | done |
| Task 22B | Perform pre-release Git repository audit and propose clean 48-file commit plan | Solo Dev / Antigravity | done |
| Task 22C | Stage and commit the approved 48-file release (`6b31e67`) without local artifacts | Solo Dev / Antigravity | done |
| Task 23 | Audit pre-flight config, create `run_test_final.bat` with preflight & log guards (`23A`/`23B`), and verify dataset split counts (`23C`) | Solo Dev / Antigravity | done |
| Task 24A | Run read-only analysis (`test_final_analysis/`) and export held-out dashboard JSON (`run_test_final_v1.json`) | Solo Dev / Antigravity | done |
| Task 24B | Complete final submission documentation (`README.md`, `docs/RESULTS.md`, `backend/eval/results/README.md`, `docs/DISCLOSURES.md`, `DECISIONS.md`, `TASKS.md`) | Solo Dev / Antigravity | done |
