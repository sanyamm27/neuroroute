# NeuroRoute

**Adaptive AI Inference Routing Architecture** — SpectoV National Hackathon (`SNH'26`), AI Track, Problem Statement `SNH-AI-02`.

Instead of routing every prompt through a single static `Input -> Model -> Output` pipeline, NeuroRoute builds a per-query execution plan inside configurable token, latency, and cost budgets, logs full per-step telemetry to SQLite, and compares adaptive routing directly against fixed baselines.

## Core Features & Pipelines

NeuroRoute exposes four comparable pipelines behind one gateway contract (`POST /query`):

1. **`always_small`** — Fixed direct generation using the `small` model role (`small_llm`).
2. **`always_large`** — Fixed direct generation using the `large` model role (`large_llm`).
3. **`fixed_rag`** — Fixed dense retrieval (`retriever`, `top_k=3`) followed by strict grounded generation (`medium_llm`).
4. **`neuroroute_rules`** — Adaptive rule-based pathway:
   - Heuristic complexity estimation (`easy`, `moderate`, `high_risk`, calculation/retrieval flags)
   - Deterministic calculator tool execution (`tool:calculator` + `small_llm`) for arithmetic requests
   - Optional dense similarity probe (`PROBE_SCORE_THRESHOLD = 0.4019`) across non-tool queries so retrieval runs only when relevant context matches
   - Soft grounded RAG generation for adaptive retrieval vs. general small/medium/large generation
   - Confidence evaluation, evidence-gated optional verifier (`verifier_llm`), and bounded escalation (`MAX_ESCALATIONS = 2`, including `context_free_fallback` on RAG abstention and capability-aware model upgrade checks)

Additional capabilities:
- **Live & Offline Web UI (`frontend/`)**: Playground (`/`), sequential 4-pipeline Compare (`/compare`), Benchmark Dashboard (`/dashboard`), Live + Recorded Trace Explorer (`/traces`), and Architecture & Disclosures (`/about`).
- **Deterministic Offline Evaluation (`backend/scripts/`)**: 170-item stratified benchmark (`85` tuning / `85` held-out test), exact grader (`contains_any`, `numeric`, `safety_rubric`), read-only statistical analyzer, and credential-scrubbed dashboard JSON exporter.

## Architecture & Major Components

Backend modular pipeline (`backend/app/`):
- **Pipeline modules:** `gateway`, `estimator`, `router`, `executor`, `confidence`, `escalation`, `telemetry`
- **Supporting modules:** `llm` (OpenAI-compatible `httpx` client, `MockLLMClient`, placeholder `pricing.json`), `retrieval` (`SentenceTransformerEmbedder`, NumPy dot-product index over SQuAD v1.1 dev paragraphs), `tools` (AST-allowlisted `calculator`), and `evaluation` (benchmark schemas & grader)

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for schemas and data flow diagrams.

## Technology Stack

- **Backend:** Python 3.12 (`backend/.venv`), FastAPI, Uvicorn, Pydantic, SQLite (`sqlite3`), `httpx`, `numpy`, `sentence-transformers` (`all-MiniLM-L6-v2`), `python-dotenv`, `pytest`
- **Local / OpenAI-Compatible Inference:** Local Ollama (`/v1/chat/completions`, `llama3.2:3b` across roles in evaluated runs) or `LLM_MOCK=true` offline mock mode
- **Frontend:** React 18, Vite 6, Tailwind CSS 3, React Router (`7.18.7`), Recharts (`3.11.3`)

## Repository Structure

```text
NeuroRoute/
├── backend/
│   ├── app/                  # FastAPI gateway, router, executor, telemetry, llm, retrieval, tools, evaluation
│   ├── eval/results/         # Saved benchmark runs & read-only analysis outputs (git-ignored)
│   ├── scripts/              # Benchmark runner, analyzer, exporters, & Windows batch runners
│   ├── tests/                # Offline pytest suite (205 passing tests)
│   └── requirements.txt
├── data/
│   ├── benchmark/            # benchmark.jsonl (170 items), MANIFEST.json, REVIEW_SHEET.md
│   ├── index/                # Prebuilt dense retrieval index & passage metadata
│   └── corpus.jsonl          # Local SQuAD v1.1 passage collection
├── docs/                     # ARCHITECTURE.md, RESULTS.md, DISCLOSURES.md, DECISIONS.md, TASKS.md, CHANGELOG.md
├── eval/README.md            # Benchmark split discipline, grading rules, and integrity rules
├── frontend/                 # React + Vite + Tailwind web application & static /public/data exports
├── .env.example              # Backend environment variable template
└── README.md
```

## Installation & Setup

### 1. Backend (`backend/.venv`)

From the repository root:

```powershell
py -3.12 -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

### 2. Frontend (`frontend/`)

From `frontend/`:

```powershell
npm install
```

### 3. Environment Configuration

Copy the repository template to `.env` (never commit `.env` or API credentials):

```powershell
copy .env.example .env
```

- Set `LLM_MOCK=true` for offline UI/smoke checks, or configure OpenAI-compatible `LLM_<ROLE>_BASE_URL`, `LLM_<ROLE>_API_KEY`, `LLM_<ROLE>_MODEL` (e.g., local Ollama at `http://127.0.0.1:11434/v1` with `LLM_MOCK=false`, `LLM_CACHE_ENABLED=false`, `LLM_TIMEOUT_S=240`).
- Optionally copy `frontend/.env.example` to `frontend/.env` if overriding `VITE_API_BASE` (defaults to `http://127.0.0.1:8000`).

## Running the Application & Tests

### Start Backend API

```powershell
cd backend
.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Verify health (`GET /health`):

```powershell
curl http://127.0.0.1:8000/health
```

### Start Frontend UI

```powershell
cd frontend
npm run dev
```

Open `http://localhost:5173`. Production build check: `npm run build` (outputs to `frontend/dist/`). See [frontend/README.md](frontend/README.md) for UI details.

### Using Playground and Compare

- **Playground (`/`):** Select a pipeline (`neuroroute_rules` by default) or click one of six sample prompt chips to inspect estimator features, probe score, pathway graph, confidence report, retrieved passages, and latency/tokens live—or switch to **Recorded Examples** when offline.
- **Compare (`/compare`):** Submit one shared query to run `always_small` -> `always_large` -> `fixed_rag` -> `neuroroute_rules` sequentially (avoiding local CPU contention) and compare latency, token totals, routing explanations, and errors side by side.
- **Dashboard (`/dashboard`), Traces (`/traces`), & About (`/about`):** Inspect exported `tuning_v3` and `test_final_v1` benchmarks, inspect live SQLite or recorded per-query traces, and toggle Light/Dark mode.

### Run Backend Tests (Offline Suite)

```powershell
cd backend
.venv\Scripts\python.exe -m pytest
```

## Benchmark Evaluation & Summary Results

The benchmark in `data/benchmark/benchmark.jsonl` (`170` items, seed `2026`, SHA-256 `b2cf4451f78e3c12b8e191a6ff2227e988b91a4c8ee0a8263f0546535ef527ea`) is split 50/50 into `85` tuning items and `85` held-out test items.

- Controlled held-out execution wrapper: `backend\scripts\run_test_final.bat` (runs `scripts\run_benchmark.py --split test --output-dir eval/results/test_final --run-tag test_final_v1 --db-path ../data/test_final.db` with overwrite guards and Ollama preflight ping).
- Read-only analysis: `backend\.venv\Scripts\python.exe backend\scripts\analyze_results.py --run-dir <run_dir> --db-path <db_path> --out <out_dir>`
- Static dashboard export: `backend\.venv\Scripts\python.exe backend\scripts\export_dashboard_data.py --run-dir <run_dir> --db-path <db_path> --out-dir frontend\public\data`

Headline held-out **`test_final_v1`** accuracy (`n=85` per pipeline, local `llama3.2:3b` across all roles, placeholder costs unavailable):
- `always_small`: `52/85` (`61.18%`)
- `always_large`: `52/85` (`61.18%`)
- `fixed_rag`: `36/85` (`42.35%`)
- `neuroroute_rules`: **`69/85` (`81.18%`)**

## Documentation Links

- [Benchmark Results (`tuning_v3` & `test_final_v1`)](docs/RESULTS.md)
- [Limitations & Third-Party Disclosures](docs/DISCLOSURES.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [Evaluation Protocol](eval/README.md) & [Result Artifact Guide](backend/eval/results/README.md)
- [Design Decisions](docs/DECISIONS.md), [Tasks](docs/TASKS.md), & [Changelog](docs/CHANGELOG.md)
- [Frontend Guide](frontend/README.md)
