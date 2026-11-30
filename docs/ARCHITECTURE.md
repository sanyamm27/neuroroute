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

**Status:** TBD (schemas will be defined in `backend/app/schemas.py` in Task 2).
