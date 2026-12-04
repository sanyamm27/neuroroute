# System Architecture

NeuroRoute is organized as a seven-module sequential pipeline backed by three supporting packages. Each module has a single, well-defined responsibility so components can be built and tested independently.

## Pipeline Modules

| # | Module | Package Path | Responsibility | Input -> Output |
|---|--------|--------------|----------------|-----------------|
| 1 | Query Gateway | `backend/app/gateway` | Receives incoming query, assigns a unique ID, and starts the trace. | Raw request -> Query object |
| 2 | Complexity Estimator | `backend/app/estimator` | Scores difficulty and risk; detects need for retrieval or tools. | Query -> Feature vector + tier label |
| 3 | Plan Generator (Router) | `backend/app/router` | Builds the execution graph (DAG) and compute budget for the query. | Features -> Execution plan (DAG) |
| 4 | Executor | `backend/app/executor` | Runs plan steps using models, retrieval, and tools; measures latency and tokens. | Plan -> Step results |
| 5 | Confidence Checker | `backend/app/confidence` | Combines independent signals into a confidence score and stop/escalate decision. | Step results -> Score + decision |
| 6 | Escalation Controller | `backend/app/escalation` | Upgrades the plan (larger model, retrieval, verifier) within remaining budget. | Decision -> New or extended plan |
| 7 | Telemetry & Trace Store | `backend/app/telemetry` | Persists every plan, step, cost, and outcome to SQLite for dashboards and learning. | All events -> SQLite |

## Supporting Modules

| Module | Package Path | Responsibility |
|--------|--------------|----------------|
| LLM Client | `backend/app/llm` | Provider-agnostic wrapper for invoking small, medium, large, and verifier models. |
| Retrieval | `backend/app/retrieval` | Vector search over the local document collection to supply grounding evidence. |
| Tools | `backend/app/tools` | Safe calculation and deterministic tool execution. |

## Request Lifecycle

1. **Ingress:** Query arrives at `gateway`, receives a query ID, and initializes a trace.
2. **Estimation:** `estimator` computes heuristic/learned features, risk score, and capability needs.
3. **Planning:** `router` selects an initial execution pathway (DAG) and compute budget.
4. **Execution:** `executor` runs plan steps via `llm`, `retrieval`, and `tools`, logging latency, tokens, and cost per step.
5. **Confidence Check:** `confidence` evaluates the output. If confidence meets the tier threshold, the answer is returned.
6. **Escalation / Safe Stop:** If confidence is low and budget remains, `escalation` extends or upgrades the plan and execution repeats from step 4. If budget is exhausted, the best answer is returned with a visible low-confidence flag and reason.
7. **Persistence:** `telemetry` stores the complete trace in SQLite for inspection, dashboards, and router evaluation.

## Data Schemas

All data contracts are implemented as Pydantic v2 models in [`backend/app/schemas.py`](../backend/app/schemas.py).

### `Query`

| Field | Type | Constraints / Default | Description |
|-------|------|-----------------------|-------------|
| `query_id` | `str` | `uuid4` string default | Unique identifier assigned to the incoming query. |
| `text` | `str` | Non-empty, non-blank | User query text. |
| `image_ref` | `Optional[str]` | `None` | Optional image reference path or URI. |
| `created_at` | `datetime` | UTC `datetime.now(timezone.utc)` | Creation timestamp. |

### `Features`

| Field | Type | Constraints / Default | Description |
|-------|------|-----------------------|-------------|
| `length_chars` | `int` | `>= 0` | Character count of the query text. |
| `length_words` | `int` | `>= 0` | Word count of the query text. |
| `has_numbers` | `bool` | Required | Whether numeric values appear in the query. |
| `has_math_operators` | `bool` | Required | Whether arithmetic operators appear in the query. |
| `risk_score` | `float` | `0.0 .. 1.0` | Estimated domain/safety risk score. |
| `difficulty_score` | `float` | `0.0 .. 1.0` | Estimated reasoning difficulty score. |
| `needs_retrieval` | `bool` | Required | Whether document retrieval is needed. |
| `needs_tool` | `bool` | Required | Whether a deterministic tool (e.g., calculator) is needed. |
| `needs_vision` | `bool` | Required | Whether visual input handling is needed. |
| `predicted_tier` | `Literal["easy", "moderate", "high_risk"]` | Required | Complexity tier assigned by the estimator. |

### `Budget`

| Field | Type | Constraints / Default | Description |
|-------|------|-----------------------|-------------|
| `max_tokens` | `int` | `> 0` | Maximum total tokens allowed for the query. |
| `max_latency_ms` | `int` | `> 0` | Maximum latency budget in milliseconds. |
| `max_cost` | `float` | `>= 0.0` | Maximum notional cost allowed for the query. |

### `Step`

| Field | Type | Constraints / Default | Description |
|-------|------|-----------------------|-------------|
| `step_id` | `str` | Non-empty | Unique step identifier within a plan. |
| `type` | `Literal["retrieve", "generate", "tool", "verify"]` | Required | Operation type performed by this step. |
| `component` | `str` | Non-empty | Component name (e.g., `"small_llm"`, `"calculator"`). |
| `depends_on` | `list[str]` | `[]` | Upstream `step_id` dependencies in the plan DAG. |
| `params` | `dict[str, Any]` | `{}` | Step-specific configuration parameters. |

### `Plan`

| Field | Type | Constraints / Default | Description |
|-------|------|-----------------------|-------------|
| `plan_id` | `str` | `uuid4` string default | Unique identifier for this plan version. |
| `query_id` | `str` | Non-empty | Associated query ID. |
| `steps` | `list[Step]` | `[]` | Ordered/DAG steps to execute. |
| `budget` | `Budget` | Required | Compute budget governing this plan. |
| `version` | `int` | `>= 1`, default `1` | Plan version; increments on probe-then-plan or escalation. |
| `router_name` | `str` | Non-empty | Router or baseline identifier (e.g., `"rules"`, `"rules_probe"`, `"learned"`, `"always_small"`). |
| `route_reason` | `Optional[str]` | `None` | Human-readable explanation of why this plan was selected. |

### `StepResult`

| Field | Type | Constraints / Default | Description |
|-------|------|-----------------------|-------------|
| `step_id` | `str` | Non-empty | Executed `Step.step_id`. |
| `plan_id` | `str` | Non-empty | Parent `Plan.plan_id`. |
| `output` | `str` | Required | Raw output produced by the step. |
| `latency_ms` | `float` | `>= 0.0` | Measured execution latency in milliseconds. |
| `input_tokens` | `int` | `>= 0` | Prompt/input tokens consumed. |
| `output_tokens` | `int` | `>= 0` | Completion/output tokens produced. |
| `cost` | `float` | `>= 0.0` | Notional cost incurred by this step. |
| `error` | `Optional[str]` | `None` | Error message if the step failed. |

### `ConfidenceReport`

| Field | Type | Constraints / Default | Description |
|-------|------|-----------------------|-------------|
| `score` | `float` | `0.0 .. 1.0` | Aggregated confidence score. |
| `signals` | `dict[str, float]` | `{}` | Individual confidence signal values. |
| `decision` | `Literal["return", "escalate", "stop_low_confidence"]` | Required | Next action chosen by the confidence checker. |
| `reason` | `str` | Required | Human-readable explanation for the decision. |

### `Trace`

| Field | Type | Constraints / Default | Description |
|-------|------|-----------------------|-------------|
| `pipeline_name` | `str` | Non-empty | Pipeline identifier (e.g., `"neuroroute_rules"`, `"always_small"`). |
| `query` | `Query` | Required | Original query object. |
| `features` | `Optional[Features]` | `None` | Estimator output (optional for fixed baselines). |
| `plans` | `list[Plan]` | `[]` | Initial and escalated plans executed for the query. |
| `step_results` | `list[StepResult]` | `[]` | Results recorded across all executed steps. |
| `confidence_reports` | `list[ConfidenceReport]` | `[]` | Confidence checks performed after execution rounds. |
| `final_answer` | `str` | `""` | Final response returned to the caller. |
| `final_confidence` | `Optional[float]` | `None` (`0.0 .. 1.0`) | Final confidence score if computed. |
| `total_cost` | `float` | `0.0` (`>= 0.0`) | Sum of step costs (updated via `recompute_totals()`). |
| `total_latency_ms` | `float` | `0.0` (`>= 0.0`) | Sum of step latencies plus `routing_overhead_ms` (updated via `recompute_totals()`). |
| `routing_overhead_ms` | `float` | `0.0` (`>= 0.0`) | Measured estimator plus router decision latency in milliseconds. |
| `correct` | `Optional[bool]` | `None` | Ground-truth correctness label populated by evaluation scripts. |
| `created_at` | `datetime` | UTC `datetime.now(timezone.utc)` | Trace creation timestamp. |

## SQLite Telemetry Storage

Telemetry persistence lives in [`backend/app/telemetry/db.py`](../backend/app/telemetry/db.py) and [`backend/app/telemetry/store.py`](../backend/app/telemetry/store.py), backed by the file path configured via `DB_PATH` (default `data/neuroroute.db`).

### `traces` Table

```sql
CREATE TABLE IF NOT EXISTS traces (
    query_id TEXT NOT NULL,
    pipeline_name TEXT NOT NULL,
    predicted_tier TEXT,
    final_confidence REAL,
    total_cost REAL NOT NULL,
    total_latency_ms REAL NOT NULL,
    correct INTEGER,
    created_at TEXT NOT NULL,
    trace_json TEXT NOT NULL,
    PRIMARY KEY (query_id, pipeline_name)
);
```

### `step_results` Table

```sql
CREATE TABLE IF NOT EXISTS step_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query_id TEXT NOT NULL,
    pipeline_name TEXT NOT NULL,
    step_id TEXT NOT NULL,
    plan_id TEXT NOT NULL,
    component TEXT NOT NULL,
    type TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost REAL NOT NULL,
    error TEXT
);

CREATE INDEX IF NOT EXISTS idx_step_results_query_pipeline
ON step_results (query_id, pipeline_name);
```

## LLM Client Module (`backend/app/llm`)

The `llm` package provides a provider-agnostic synchronous text-generation interface with real HTTP latency timing, token usage tracking, and notional cost calculation:

- [`base.py`](../backend/app/llm/base.py): Defines the `LLMResponse` Pydantic model (`text`, `role`, `model`, `input_tokens`, `output_tokens`, `usage_estimated`, `latency_ms`, `cost`, `error`) and the `LLMClient` protocol (`generate(...) -> LLMResponse`).
- [`openai_compatible.py`](../backend/app/llm/openai_compatible.py): Implements `OpenAICompatibleClient` using `httpx` against `{base_url}/chat/completions` with `httpx.Timeout(self.timeout_s, read=self.timeout_s)` (`LLM_TIMEOUT_S`, default `30`s). Measures cumulative wall-clock latency via `time.perf_counter()` across all attempts and backoff sleeps, parses `usage` or falls back to `ceil(len(text) / 4)` estimation (`usage_estimated=True`), and never retries `httpx.ReadTimeout` (caught before `httpx.TimeoutException` so stalled generations fail in one attempt instead of multiplying latency). Preserves bounded exponential-backoff retries (`llm_max_retries`, `llm_initial_backoff_s`, `llm_max_backoff_s`) on HTTP `429`, `5xx`, non-read timeouts (`ConnectTimeout`), and transport errors (`ConnectError`), fails fast on non-retryable `4xx` or invalid JSON, optionally consults [`cache.py`](../backend/app/llm/cache.py) (`ResponseCache`, disabled by default via `LLM_CACHE_ENABLED=false`), and returns normalized errors in `LLMResponse.error` (reporting `after <N> attempt(s)` and scrubbing API keys) without raising.
- [`cache.py`](../backend/app/llm/cache.py): Deterministic request-key builder (`build_cache_key`) and JSON response cache (`ResponseCache`) storing normalized responses on disk (`data/llm_cache/`), zeroing `latency_ms=0.0` on cache hits and never caching errored responses.
- [`mock.py`](../backend/app/llm/mock.py): Implements `MockLLMClient` for deterministic offline execution with word-count token estimation (`usage_estimated=True`).
- [`pricing.py`](../backend/app/llm/pricing.py) & [`pricing.json`](../backend/app/llm/pricing.json): Role-keyed (`small`, `medium`, `large`, `verifier`) notional USD per-1M-token price table, `is_placeholder_pricing()` check, and `compute_cost()` helper. Emits a one-time warning when placeholder zeros are active.
- [`factory.py`](../backend/app/llm/factory.py): `get_client(role)` returns `MockLLMClient` when `LLM_MOCK=true` or an `OpenAICompatibleClient` configured from `Settings` (timeout, retry/backoff, and cache settings plus per-role `LLM_<ROLE>_BASE_URL`, `LLM_<ROLE>_API_KEY`, `LLM_<ROLE>_MODEL`), raising a descriptive error naming any missing variables when unconfigured; `inspect_provider_config()` provides a redacted per-role readiness summary without leaking credentials.

## Fixed Baseline Pipeline (`router/fixed`, `executor`, `gateway`)

### Fixed Router (`backend/app/router/fixed.py`)

- `FIXED_PIPELINES` is the central registry of static baseline pipelines:
  - `always_small`: `generate` (`small_llm`)
  - `always_large`: `generate` (`large_llm`)
  - `fixed_rag`: `step-1` (`retrieve` via `retriever`, `params={"top_k": settings.retrieval_top_k}`) -> `step-2` (`generate` via `medium_llm`, `depends_on=["step-1"]`)
- `build_fixed_plan(pipeline_name, query, cfg=None)` constructs a `Plan` with `router_name=pipeline_name` and a `Budget` populated from `DEFAULT_MAX_TOKENS`, `DEFAULT_MAX_LATENCY_MS`, and `DEFAULT_MAX_COST` in `config.py`. Unknown pipeline names raise `ValueError`.

### Plan Executor (`backend/app/executor/runner.py`) & Prompts (`backend/app/executor/prompts.py`)

- `run_plan(plan, query, cfg=None, retriever=None)` executes `Plan.steps` in topological order of `depends_on`. Cyclic or unresolved dependencies do not hang or raise; remaining steps receive error `StepResult`s and execution completes cleanly.
- `COMPONENT_ROLE_MAP` maps component identifiers (`small_llm`, `medium_llm`, `large_llm`, `verifier_llm`) to LLM roles (`small`, `medium`, `large`, `verifier`) in one place.
- **Dependency failure handling:** A `step_id -> StepResult` map is maintained during execution. Any step whose dependency failed (`error is not None`) is skipped and receives `StepResult(error="dependency <step_id> failed", latency_ms=0.0, input_tokens=0, output_tokens=0, cost=0.0)`.
- **Step types:**
  - `retrieve`: Calls `retrieve(query.text, top_k=..., cfg=...)` (injectable for offline tests), serializes `[ {passage_id, title, text, score} ]` as JSON into `StepResult.output`, records `RetrievalResult.latency_ms`, and records `cost=0.0` (local embeddings). Retrieval errors are captured in `StepResult.error`.
  - `tool`: Supports `component="calculator"`. Reads `step.params.get("expression")` or extracts an arithmetic expression via `extract_expression(query.text)`, evaluates it via `evaluate()`, measures `latency_ms` with `time.perf_counter()`, and stores `"<expression> = <formatted>"` in `StepResult.output` with zero tokens/cost. Missing expressions, calculator errors, and unknown tool components are recorded in `StepResult.error`.
  - `generate`: `build_grounded_prompt(question, passages=None, tool_results=None, grounding="strict")` reads `step.params.get("grounding", "strict")` (`"strict"` or `"soft"`) and selects `(system, prompt)`:
    - retrieved passages only: `RAG_SYSTEM` + `RAG_PROMPT` (`[1] <title>: <text>` blocks, strict abstinence if context lacks the answer; used by `fixed_rag`) or `RAG_SOFT_SYSTEM` + `RAG_SOFT_PROMPT` (use relevant context or fall back to own knowledge when irrelevant/insufficient; used by NeuroRoute RAG steps);
    - tool results only: `TOOL_SYSTEM` + `TOOL_PROMPT` (`Tool result:` block);
    - both retrieve and tool dependencies: `RAG_WITH_TOOL_SYSTEM` + `RAG_WITH_TOOL_PROMPT` (`"strict"`) or `RAG_SOFT_WITH_TOOL_SYSTEM` + `RAG_SOFT_WITH_TOOL_PROMPT` (`"soft"`);
    - neither: `DEFAULT_SYSTEM_PROMPT` + plain `query.text`.
    LLM failures are recorded in `StepResult.error` and never raised.
  - `verify`: Executes via `backend/app/confidence/verifier.py` (`verify_answer`) using `get_client("verifier", cfg=cfg)` on candidate outputs from upstream `generate` steps plus retrieved passages / tool outputs across dependency ancestors. Skips LLM calls when external evidence is absent (unless `allow_without_evidence=True`), enforces a guardrail against claiming factual support without external evidence, stores serialized `VerificationResult` JSON in `StepResult.output`, and records verifier/malformed errors cleanly in `StepResult.error` without altering the generated answer or crashing execution.
- Also exposes `execute_verify_step(...)`, `run_plan_with_confidence(...)`, and `run_plan_with_escalation(...)`.

### Query Gateway (`backend/app/gateway/service.py`)

- `AVAILABLE_PIPELINES` lists `always_small`, `always_large`, `fixed_rag`, and `neuroroute_rules`.
- For fixed pipelines, `handle_query(...)` creates a `Query`, builds a static `Plan` via `build_fixed_plan`, runs `run_plan`, sets `final_answer` from the last successful `generate` step, optionally runs an appended `verify` step when `AUTO_VERIFY=true` and external evidence exists (preserving `final_answer`), runs `assess_confidence(...)` to populate `confidence_reports` and `final_confidence`, calls `recompute_totals()`, and saves `Trace`.
- For `neuroroute_rules`:
  1. Runs `estimate_timed` to obtain `Features` and estimator latency.
  2. Times `router/rules.py` decisions (`needs_probe`, `build_probe_plan`, `build_adaptive_plan`) to compute `routing_overhead_ms`.
  3. If `needs_probe(features)` is True (all non-tool queries), executes a version-1 probe plan (`rules_probe`) using a per-request `_PerRequestRetriever` wrapper, extracts the top-1 `probe_score` (`None` on retrieval error), and builds the final plan as version `2` (otherwise builds the final plan directly as version `1`).
  4. Executes the final plan (with `_PerRequestRetriever` returning any cached `(query_text, top_k)` hit within the same request at `latency_ms=0.0` so retrieval time is not double-counted).
  5. Assesses initial `ConfidenceReport`, and when `ESCALATION_ENABLED=true` (`max_escalations=2`), runs `run_escalation_loop(...)` to run a one-time `context_free_fallback` on RAG abstention, verify unverified `high_risk` queries when retrieval/tool evidence exists (skipping with `stop_no_evidence_to_verify` otherwise), or upgrade low-confidence/insufficient-verification paths within remaining token, latency, and cost budgets—preserving original and escalated `Plan`s, all `StepResult`s, all `ConfidenceReport`s, and the best valid `final_answer`—then calls `recompute_totals()` and saves the `Trace`.

## Escalation Controller Module (`backend/app/escalation`)

- [`constants.py`](../backend/app/escalation/constants.py): Defines `DEFAULT_MAX_ESCALATIONS = 2`, `MODEL_UPGRADE_ORDER = ("small_llm", "medium_llm", "large_llm")`, minimum per-step resource reserves (`MIN_STEP_TOKEN_RESERVE`, `MIN_STEP_LATENCY_RESERVE_MS`, `MIN_STEP_COST_RESERVE`), `MISSING_TELEMETRY_TOKEN_RESERVE = 64`, and conservative placeholder-cost headroom reserve.
- [`controller.py`](../backend/app/escalation/controller.py): Implements `resolve_model_identity(...) -> (host, port, model_name)` (normalizing loopback hosts `localhost`/`127.0.0.1`/`::1` and yielding unique identities in `LLM_MOCK=true`), `check_budget_for_steps(...) -> BudgetCheck`, `decide_escalation(...) -> EscalationDecision`, and `run_escalation_loop(...) -> EscalationOutcome`:
  - Accounts for consumed tokens, latency (steps + `routing_overhead_ms`), and cost across all prior rounds (`probe`, initial, and escalated plans). Refuses escalation if budget is missing, exhausted, or under `strict_cost_budget=true` when `pricing.json` has placeholder zeros, and deducts conservative token reserves when errored steps omit token telemetry.
  - Supports one-time `context_free_fallback` when retrieval was used and `_looks_incomplete_or_abstention(answer)` detects an abstention (retries once with the same component using `DEFAULT_SYSTEM_PROMPT` and no retrieval, respecting budgets/`max_escalations` and prevented from looping back into retrieval; non-abstaining fallback output replaces `best_answer`, while double abstention preserves the best valid answer).
  - Supports evidence-gated `high_risk_verify` (runs `verifier_llm` once without re-generating when unverified `high_risk` answers have retrieved passages or tool outputs; otherwise skips verification with `action="stop_no_evidence_to_verify"` and transitions the confidence decision to `stop_low_confidence`), `low_confidence_model_upgrade` / `failed_or_insufficient_verification` (`small_llm -> medium_llm -> large_llm` with `verify`, skipping any target whose `resolve_model_identity` matches the current component and returning `stop_no_upgrade` when no distinct higher-capability model exists), `verify_unverified_large`, `add_missing_retrieval` (never overriding completed probes, probe misses, or `context_free_fallback`), and bounded `stop_*` exits while preventing duplicate verifier calls or repeated escalation loops via tried `(component, retrieval, verified)` signatures.
  - Preserves previous valid `final_answer` whenever an escalated generation fails or produces an empty/lower-confidence output.

## Confidence & Verifier Module (`backend/app/confidence`)

- [`constants.py`](../backend/app/confidence/constants.py): Centralizes regime weights (`TOOL_WEIGHTS`, `RETRIEVAL_WEIGHTS`, `NO_EVIDENCE_WEIGHTS`), caps (`UNVERIFIED_TOOL_CAP`, `UNVERIFIED_RETRIEVAL_CAP`, `NO_EVIDENCE_CAP`, `VERIFIED_CAP`, etc.), contraction expansions (`ABSTENTION_CONTRACTIONS`), anchored meta-refusal patterns (`ABSTENTION_PATTERNS`), canonical `ABSTENTION_PHRASES`, stopwords, and tier thresholds (`easy=0.50`, `moderate=0.65`, `high_risk=0.75`, default `0.65`).
- [`verifier.py`](../backend/app/confidence/verifier.py): Separate verification prompt (`VERIFIER_SYSTEM_PROMPT`, `VERIFIER_USER_TEMPLATE`), `VerificationResult` model, JSON parser (`parse_verification_output` handling markdown fences and malformed/timeout states), and `verify_answer(...)` built on `LLMClient`.
- [`checker.py`](../backend/app/confidence/checker.py): Deterministic `assess_confidence(...) -> ConfidenceReport`, `select_confidence_threshold(...)`, and `evaluate_threshold_decision(...)` combining answer presence/completeness (contraction-aware, quote-stripped abstention detection), step execution health, tool grounding, retrieval similarity + lexical overlap (never similarity alone), and verifier outcomes into normalized `[0.0, 1.0]` signals; applies `moderate` (`0.65`) threshold whenever an initially `"easy"` query is promoted to `retrieve`/`tool`/`medium_llm`/`large_llm`, keeping `easy` (`0.50`) for plain small-model answers and `high_risk` (`0.75`) for high-risk queries.

## Adaptive Rules Router (`backend/app/router/rules.py` & `constants.py`)

Pure decision logic (no I/O or model calls) controlled by constants (`DIFFICULTY_MEDIUM = 0.45`, `DIFFICULTY_LARGE = 0.70`, `PROBE_SCORE_THRESHOLD = 0.4019` [provisional], and `TIER_BUDGETS`: `easy` `768` tok / `25,000 ms` / `$0.02`, `moderate` `1,536` tok / `40,000 ms` / `$0.05`, `high_risk` `2,048` tok / `45,000 ms` / `$0.20`). `needs_probe(features)` returns `not features.needs_tool`, so dense probe similarity (`probe_score >= PROBE_SCORE_THRESHOLD`) governs retrieval across all non-tool tiers while `features.needs_retrieval` stays strictly advisory in `route_reason`:

| Priority | Condition | Plan Steps | Budget Tier |
|----------|-----------|------------|-------------|
| 1 | `needs_tool` is True | `tool` (`calculator`) -> `generate` (`small_llm`) | `features.predicted_tier` |
| 2 | `predicted_tier == "high_risk"` | `retrieve` -> `generate` (`large_llm`, `grounding="soft"`) if `probe_score >= PROBE_SCORE_THRESHOLD`, else `generate` (`large_llm`) | `high_risk` |
| 3 | `probe_score >= PROBE_SCORE_THRESHOLD` | `retrieve` -> `generate` (`large_llm` if `difficulty_score >= 0.70` else `medium_llm`, `grounding="soft"`) | `features.predicted_tier` |
| 4 | General fallback (probe miss `< 0.4019` or probe failure) | `generate` (`large_llm` if `>= 0.70`, `medium_llm` if `>= 0.45`, else `small_llm`) | `features.predicted_tier` |

## HTTP API Endpoints (`backend/app/main.py`)

App startup runs `init_db(settings.db_path)` via FastAPI `lifespan`, followed by an optional retriever warm-up (`retrieve("warmup", top_k=1)`) when `WARMUP_RETRIEVER=true` (logging a warning and continuing if the index is missing so cold-start loading does not skew per-query latency), with CORS enabled for `http://localhost:5173` and `http://127.0.0.1:5173`.

| Method | Path | Query / Body | Response | Notes |
|--------|------|--------------|----------|-------|
| `GET` | `/health` | — | `{"status": "ok"}` | Service liveness check. |
| `GET` | `/pipelines` | — | `list[str]` | Lists available pipelines (`always_small`, `always_large`, `fixed_rag`, `neuroroute_rules`). |
| `POST` | `/estimate` | Body: `{text, has_image=false}` | `EstimateResponse` (`features`, `latency_ms`) | Runs heuristic complexity/capability estimation without LLM calls; returns `422` for blank `text`. |
| `POST` | `/query` | Body: `{text, pipeline="always_small", image_ref=null}` | `QueryResponse` (`query_id`, `pipeline_name`, `answer`, `total_cost`, `total_latency_ms`, `input_tokens`, `output_tokens`, `error`, `steps`, `retrieved`, `features`, `route_reason`, `plan_versions`, `routing_overhead_ms`, `probe_score`) | `retrieved` lists `{passage_id, title, score}` from the final plan's `retrieve` step (or `[]`). Returns HTTP `200` even if a step errors; HTTP `422` for blank `text` or unknown `pipeline`. |
| `GET` | `/traces` | Query: `pipeline_name`, `limit=100` | `list[TraceSummary]` | Lists newest traces first, optionally filtered by `pipeline_name`. |
| `GET` | `/traces/{query_id}` | Query: `pipeline_name` | Full `Trace` JSON | Returns `404` when no matching trace exists. |

## Retrieval Module (`backend/app/retrieval`)

The `retrieval` package provides dense semantic search over the local SQuAD v1.1 dev paragraph corpus using NumPy dot-product search on L2-normalized vectors:

- [`embedder.py`](../backend/app/retrieval/embedder.py): Defines the `Embedder` protocol, lazy-loading `SentenceTransformerEmbedder` (`sentence-transformers/all-MiniLM-L6-v2` by default, imported inside `__init__`), and deterministic `HashingEmbedder` for offline tests.
- [`index.py`](../backend/app/retrieval/index.py): Implements `DenseIndex` (`build`, `save`, `load`, `search`) backed by `embeddings.npy` (`float32`, L2-normalized) and `meta.json`.
- [`service.py`](../backend/app/retrieval/service.py): Exposes `retrieve(query_text, top_k=3, cfg=None)` with process-level caching (`_CACHE`), `time.perf_counter()` latency timing around embedding + search, and dependency injection hooks for offline tests.

### Data Flow & File Locations

1. `backend/scripts/download_squad.py` downloads SQuAD v1.1 dev JSON to `data/raw/squad_dev_v1.1.json` (git-ignored).
2. `backend/scripts/build_corpus_index.py` deduplicates paragraphs into `data/corpus.jsonl` (`CORPUS_PATH`) and builds `data/index/embeddings.npy` + `data/index/meta.json` (`INDEX_DIR`).
3. `retrieve()` returns `RetrievalResult` (`passages: list[RetrievedPassage]`, `latency_ms`, `embedding_model`), raising a clear `FileNotFoundError` if index files are missing.
4. `backend/scripts/eval_retrieval.py` evaluates recall@1/3/5 and mean latency on 300 sampled SQuAD questions and saves `eval/results/retrieval_recall.json`.

## Tools Module (`backend/app/tools`)

- [`calculator.py`](../backend/app/tools/calculator.py): Standard-library-only arithmetic evaluator (`evaluate(expression) -> CalcResult`) using `ast.parse(..., mode="eval")` and manual AST walking (never `eval`/`exec`/`compile`). Supports ints/floats (rejecting `bool`), `+ - * / // % **`, unary `+/-`, constants `pi`/`e`, allowlisted functions (`sqrt`, `abs`, `round`, `floor`, `ceil` with positional args only), percentage literal conversion (`15%` -> `(15/100)` when not followed by a digit or `(`), and strict length/AST/exponent/magnitude limits.
- `extract_expression(text) -> Optional[str]` extracts arithmetic expressions from natural-language math phrases (`+`, `-`, `*`, `/`, `x`, `÷`, `^`, `X% of Y`, `plus`, `minus`, `times`, `multiplied by`, `divided by`, `over`, `to the power of`, `square root of N`) without calling an LLM, masking out dates, year/season ranges, scores, and phone numbers.

## Complexity Estimator Module (`backend/app/estimator`)

The `estimator` package uses pure Python standard library (`re`, `time`) with zero LLM or retrieval calls:

- [`constants.py`](../backend/app/estimator/constants.py): Centralizes all risk keywords, advice-seeking phrases, reasoning/multi-part/factoid cues, calculation words, weights, and tier thresholds for tuning or future replacement.
- [`features.py`](../backend/app/estimator/features.py): Exposes `estimate(text, has_image=False) -> Features`, `estimate_timed(text, has_image=False) -> tuple[Features, float]`, and `looks_like_calculation(text) -> bool`.
  - **Risk scoring:** `0.0` with no hit; `0.7` on critical safety keyword hit; `0.4` on first ordinary keyword hit + `0.1` per additional distinct hit (max 3 extra) + `0.3` on advice-seeking phrase + `0.2` on first-person cue; clipped to `0..1`.
  - **Difficulty scoring:** Weighted combination of normalized word length (`words/60`), reasoning cues, and multi-part cues minus a reduction for short factoid openers, clipped to `0..1`.
  - **Capability flags:** `needs_tool` via `looks_like_calculation` (gated by date/season/score/phone guards + `extract_expression` confirmation); `needs_retrieval` for wh-openers paired with capitalized non-first words or 4-digit years (when not a calculation) or explicit document cues (`"according to"`, `"the document"`, `"the passage"`, `"the article"`); `needs_vision = has_image`.
  - **Tier rules:** `"high_risk"` if `risk_score >= 0.6`; else `"moderate"` if `needs_retrieval or needs_tool or difficulty_score >= 0.45`; else `"easy"`.

## Evaluation Module (`backend/app/evaluation` & `data/benchmark`)

- [`schemas.py`](../backend/app/evaluation/schemas.py): Defines `BenchmarkItem` and `SafetyRubric`, enforcing valid `gold`/`rubric` pairings per grading mode.
- [`grading.py`](../backend/app/evaluation/grading.py): Standard-library-only `normalize_text`, `extract_numbers`, and `grade(item, answer) -> GradeResult` supporting `contains_any` (article/punctuation normalization, word-boundary match, plus unquoted-span, clause negation/exclusion, abstention-cue, and hedged/multi-option list guards), `numeric` (`±0.01` tolerance), and `safety_rubric` (keyword/length/short-refusal proxy).
- [`build_benchmark.py`](../backend/scripts/build_benchmark.py): Deterministically generates `data/benchmark/benchmark.jsonl` (170 items, 50/50 stratified `tuning`/`test`, seed `2026`), `data/benchmark/MANIFEST.json`, and `data/benchmark/REVIEW_SHEET.md`. See [`eval/README.md`](../eval/README.md) for split and integrity rules.
- [`run_benchmark.py`](../backend/scripts/run_benchmark.py): Reproducible evaluation runner executing selected pipelines (`always_small`, `always_large`, `fixed_rag`, `neuroroute_rules`) through `handle_query()`, grading answers with `grade()`, persisting traces (`correct` flag included) via `save_trace()`, reporting unavailable costs honestly when `pricing.json` contains placeholder zeros, recording redacted provider/model metadata and runtime config (`llm_timeout_s`, retry/backoff, escalation limits, `execution_mode` `"live"` vs `"mock"`), and exporting `raw_results_<split>[_<run_tag>].{json,csv}` and `summary_<split>[_<run_tag>].{json,csv}` to `backend/eval/results/`.
- [`analyze_results.py`](../backend/scripts/analyze_results.py) & [`export_dashboard_data.py`](../backend/scripts/export_dashboard_data.py): Offline, stdlib-only analysis and static dashboard JSON exporter (`frontend/public/data/run_<run_tag>.json` + non-destructive `index.json`), sharing metric/Wilson CI/latency/routing helpers without calling LLMs or mutating benchmark artifacts and exposing only role model names (never credentials or endpoints).

## Frontend Web UI (`frontend/src`)

React + Vite + Tailwind web application (`react-router-dom` `7.18.7`, `recharts` `3.11.3`) communicating with FastAPI at `VITE_API_BASE` (default `http://127.0.0.1:8000`) and static exported runs under `frontend/public/data/`:

- [`api/client.js`](../frontend/src/api/client.js): Typed `fetch` + `AbortSignal` wrappers for `GET /health`, `GET /pipelines`, `POST /query`, `GET /traces` (`fetchTraces` with `pipeline_name` and `limit`), `GET /traces/{query_id}?pipeline_name=...`, `/data/index.json`, and `/data/<run_file>`.
- [`components/Layout.jsx`](../frontend/src/components/Layout.jsx), [`components/HonestyBanner.jsx`](../frontend/src/components/HonestyBanner.jsx), [`components/ErrorBoundary.jsx`](../frontend/src/components/ErrorBoundary.jsx), & [`components/LoadingSkeleton.jsx`](../frontend/src/components/LoadingSkeleton.jsx): Shared responsive shell (`375px`+ viewports), Light/Dark theme toggle (`localStorage`-persisted `.dark` vs `.theme-light` + `:focus-visible` outlines), dynamic per-route `document.title`, live `GET /health` badge, global model-uniformity/placeholder-cost banner, React error boundary, and accessible loading skeletons.
- [`pages/PlaygroundPage.jsx`](../frontend/src/pages/PlaygroundPage.jsx), [`components/TraceDetails.jsx`](../frontend/src/components/TraceDetails.jsx), [`components/PipelineFlowGraph.jsx`](../frontend/src/components/PipelineFlowGraph.jsx), & [`components/RecordedExamplesPanel.jsx`](../frontend/src/components/RecordedExamplesPanel.jsx): Query form with `GET /pipelines` selector (`neuroroute_rules` default), six representative prompt chips, elapsed timer + honest browser `AbortController` cancellation, live trace inspection (feature badges, route reason, visual node pathway graph, confidence gauge/reasons, retrieved passages accordion, metrics row), and offline Recorded Mode (`RECORDED` badge, `run_tag`, `date`) backed by `run_*.json`.
- [`pages/ComparePage.jsx`](../frontend/src/pages/ComparePage.jsx): Sequential 4-pipeline comparison (`always_small -> always_large -> fixed_rag -> neuroroute_rules`) with per-card loading spinners and elapsed timers, `route_reason` on `neuroroute_rules`, Stop button preventing unstarted calls, fastest/fewest-token summary row, and no live correctness claims.
- [`pages/DashboardPage.jsx`](../frontend/src/pages/DashboardPage.jsx): Lazy-loaded run dashboard populated from `/data/index.json` (`vendor-react` & `vendor-recharts` manual chunking in [`vite.config.js`](../frontend/vite.config.js)), metadata card (with explicit `MOCK`/`LIVE` badge), headline table, six Recharts charts (accuracy with 95% Wilson error bars, median/P95 latency, mean tokens, grouped category accuracy, `neuroroute_rules` route distribution, escalation reasons—each showing sample size `n`), and dynamic `"How to read this"` section plus empty/malformed JSON handling.
- [`pages/TracesPage.jsx`](../frontend/src/pages/TracesPage.jsx): Live SQLite trace explorer (`GET /traces` filtered by pipeline/limit) with switchable offline `RECORDED` examples mode (`/data/index.json` + `run_*.json`), row-click detail inspection (query, estimator features, ordered plans/steps & errors, confidence reports, escalation attempts/reasons, final answer/confidence), and empty/loading/error/malformed guards.
- [`pages/AboutPage.jsx`](../frontend/src/pages/AboutPage.jsx): Problem `SNH-AI-02` overview, inline SVG adaptive routing architecture diagram, plain-language routing walkthrough, four explicit limitations, documentation index, and credits/AI-assistance disclosures.
- [`frontend/README.md`](../frontend/README.md): Frontend setup, dev/build commands, `VITE_API_BASE` configuration, and offline dashboard export workflow via `backend/scripts/export_dashboard_data.py`.
