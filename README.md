# NeuroRoute

NeuroRoute is an adaptive AI inference system (SpectoV National Hackathon SNH'26, problem SNH-AI-02) that builds a custom execution plan per query instead of using a fixed Input -> Model -> Output pipeline. It estimates query complexity and risk, selects an execution path (small LLM, retriever + medium LLM, large LLM, calculator tool, verifier model), scores its own confidence, escalates only when confidence is low and compute budget remains, and records per-step latency, token, and cost telemetry in SQLite.

## Setup and Run

### Backend

Create and use a Python 3.12 virtual environment in `backend/.venv`:

```bash
py -3.12 -m venv backend/.venv
backend/.venv/Scripts/python -m pip install -r backend/requirements.txt
cd backend
.venv/Scripts/python -m uvicorn app.main:app --reload
```

Verify the health endpoint:

```bash
curl http://localhost:8000/health
```

Run backend tests:

```bash
cd backend
.venv/Scripts/python -m pytest
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite (by default `http://localhost:5173`) to view the NeuroRoute placeholder page.
