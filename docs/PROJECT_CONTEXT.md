# Project Context

**Project:** NeuroRoute — Adaptive AI Inference Architecture  
**Event:** SpectoV National Hackathon (SNH'26), AI Track — Problem Statement `SNH-AI-02`  
**Participation:** Individual (solo developer)

## Core Idea

Instead of a fixed `Input -> Model -> Output` pipeline, NeuroRoute builds a custom execution plan per query. For each request, it:

1. Estimates query complexity, risk, and capability needs (retrieval, calculation tool, optional vision).
2. Generates a per-query execution plan (DAG of steps) within a compute budget (tokens, latency, cost) choosing among a small LLM, retriever + medium LLM, large LLM, calculator tool, and verifier model.
3. Executes the plan while recording latency, token counts, and notional cost for every step.
4. Scores answer confidence from multiple independent signals.
5. Escalates to a stronger pathway only when confidence is below threshold and budget remains, returning an explicit low-confidence flag if the budget is exhausted.
6. Stores full decision traces in SQLite for live pathway visualization and empirical comparison against fixed baselines.

## Fixed Pipeline & Supporting Modules

Pipeline modules (fixed names — do not rename):
1. `gateway`
2. `estimator`
3. `router` (plan generator)
4. `executor`
5. `confidence`
6. `escalation`
7. `telemetry`

Supporting modules:
- `llm` (provider-agnostic model client)
- `retrieval` (vector search)
- `tools` (calculator)

## Tech Stack

- **Backend:** Python 3.11+, FastAPI, Pydantic, SQLite (`sqlite3` or SQLAlchemy), pytest
- **Retrieval:** ChromaDB or FAISS (to be decided in a later task)
- **ML:** scikit-learn (to be added in a later task)
- **Frontend:** React + Vite + Tailwind CSS
- **Evaluation:** Scripts in `/eval` using `pandas` and `matplotlib`
