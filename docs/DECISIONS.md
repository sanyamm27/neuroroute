# Architecture & Design Decisions

| Date | Decision | Reason |
|------|----------|--------|
| 2026-12-01 | Use Python 3.11+ with FastAPI and Pydantic for the backend | Single language across backend API, ML/estimator, and evaluation scripts; native async support and clean schema validation. |
| 2026-12-01 | Use React + Vite + Tailwind CSS for the frontend | Fast local development and full UI control for live pathway visualization, compare mode, and telemetry dashboards. |
| 2026-12-01 | Use SQLite for telemetry and trace storage | Zero-setup, file-based persistence that is easy to inspect, back up, and query from evaluation scripts. |
| 2026-12-01 | Use a notional per-token cost price table alongside real measured latency | Free-tier or local models report zero monetary cost; a documented notional price table enables fair cost comparison across model sizes. |
| 2026-12-01 | Include `pipeline_name` on `Trace` | Allows all baselines (`always_small`, `always_large`, `fixed_rag`) and NeuroRoute variants to share one uniform trace schema and storage pipeline. |
| 2026-12-01 | Include nullable `correct` field on `Trace` | Keeps online inference decoupled from ground-truth grading while allowing evaluation scripts to record correctness back onto stored traces. |
| 2026-12-01 | Use `(query_id, pipeline_name)` as the unique primary key in SQLite `traces` | Enables storing and replacing one trace per `(query_id, pipeline_name)` pair so the same benchmark query can be compared side by side across pipelines without duplicates. |
| 2026-12-01 | Standardize backend runtime on Python 3.12 in `backend/.venv` | Python 3.12 (`py -3.12 -m venv backend\.venv`) satisfies the Python 3.11+ target and isolates project dependencies cleanly inside `backend/.venv`. |
| 2026-12-01 | Use a single OpenAI-compatible HTTP client (`httpx`) behind `LLMClient` | Keeps all model providers swappable via `.env` (`base_url`, `api_key`, `model`) without adding provider-specific SDKs. |
| 2026-12-01 | Key notional per-token pricing by role (`small`, `medium`, `large`, `verifier`) in `pricing.json` | Allows model swaps without changing cost accounting logic; starts with explicit placeholder zeros until benchmark models are selected. |
| 2026-12-01 | Return transport/HTTP failures in `LLMResponse.error` instead of raising | Enables the executor and escalation controller to record failed steps in telemetry and handle fallbacks cleanly. |
| 2026-12-01 | Limit `executor/runner.py` to `generate` steps for now | Keeps fixed baselines simple and testable before retrieval, tool execution, and verification are implemented; other step types return `"step type not implemented yet"`. |
| 2026-12-01 | Record LLM errors in `StepResult.error` instead of raising in `run_plan` | Ensures failed runs still produce a complete, persisted `Trace` for reliability telemetry and future escalation. |
| 2026-12-01 | Return HTTP `200` with `error` populated on LLM failure in `POST /query` | Distinguishes request validation errors (`422` for blank text or unknown pipeline) from upstream execution outcomes that still produce a saved trace. |
| 2026-12-01 | Centralize component-to-role mapping (`COMPONENT_ROLE_MAP`) in `backend/app/executor/runner.py` | Avoids duplicating component-to-LLM-role translation across modules until more component types are added. |
| 2026-12-01 | Use a NumPy brute-force dense index instead of FAISS or ChromaDB | The SQuAD dev corpus is ~2,000 unique paragraphs; exact dot-product search in NumPy is sub-millisecond and avoids native-library/C++ wheel risk on Windows/Python 3.14.3. |
| 2026-12-01 | Use SQuAD v1.1 dev unique paragraphs as the retrieval document collection | Publicly documented, deterministic dataset with gold paragraph links for computing objective recall@k metrics. |
| 2026-12-01 | Use `sentence-transformers/all-MiniLM-L6-v2` as the default embedding model | Compact, fast 384-dim sentence embedding model suitable for local CPU retrieval; configurable via `EMBEDDING_MODEL`. |
| 2026-12-01 | Store `retrieve` step passages as a JSON string in `StepResult.output` | Keeps `schemas.py` (`StepResult.output: str`) unchanged while preserving full `{passage_id, title, text, score}` provenance in traces. |
| 2026-12-01 | Skip downstream steps with `"dependency <step_id> failed"` when an upstream step errors | Prevents wasted LLM calls on missing context and keeps cyclic or failed DAGs deterministic without raising. |
| 2026-12-01 | Record `cost=0.0` for local `retrieve` steps while counting measured `latency_ms` | Embeddings and dot-product search execute locally with zero token/API cost, whereas latency directly affects end-to-end budget and UX. |
| 2026-12-01 | Standardize RAG prompt constants (`RAG_SYSTEM`, `RAG_PROMPT`) in `backend/app/executor/prompts.py` | Grounded generation uses numbered `[1] <title>: <text>` context blocks and explicitly instructs the model to abstain when the context lacks the answer. |
| 2026-12-01 | Implement calculator via manual `ast.parse(mode="eval")` allowlist walker instead of `eval`/`exec`/`compile` | Prevents arbitrary code execution, attribute access, imports, and resource exhaustion from untrusted query text. |
| 2026-12-01 | Convert standalone `<number>%` (not followed by a digit or `(`) to `(<number>/100)` before AST parsing | Supports natural percentage queries like `15% * 200` while preserving binary `%` as modulo (`10 % 3`). |
| 2026-12-01 | Enforce calculator safety bounds (<=200 chars, <=100 AST nodes, `**` base <=1e6 & exp <=1000, result <=1e100) | Rejects pathological inputs such as `9**9**9` instantaneously without hanging or memory spikes. |
| 2026-12-01 | Keep `extract_expression` regex-based for now | Fast, zero-cost, deterministic extraction for common math phrases; an LLM-assisted extractor can be added later if needed. |
| 2026-12-01 | Format `tool` step output as `"<expression> = <formatted>"` | Gives downstream LLM prompts and human trace viewers both the evaluated expression and its exact formatted value. |
| 2026-12-01 | Warm up the retrieval index once during FastAPI `lifespan` (`WARMUP_RETRIEVER=true`) | Removes one-time model/index cold-start time from per-query latency measurements while logging only a warning if index files are missing. |
