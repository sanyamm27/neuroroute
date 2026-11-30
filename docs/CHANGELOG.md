# Changelog

## 2026-12-01

- **Task 1 (Scaffold):** Initialized repository structure (`backend/`, `frontend/`, `eval/`, `data/`, `docs/`), minimal FastAPI app with `GET /health` endpoint and `pytest` health check, environment configuration loader (`config.py`), placeholder `schemas.py`, empty pipeline/supporting packages with responsibility docstrings, Vite + React + Tailwind placeholder frontend titled "NeuroRoute", `.env.example`, `.gitignore`, `README.md`, and shared project documentation under `docs/`.
- **Task 2 (Schemas & Telemetry):** Implemented Pydantic v2 contracts (`Query`, `Features`, `Budget`, `Step`, `Plan`, `StepResult`, `ConfidenceReport`, `Trace` with `recompute_totals()`) in `backend/app/schemas.py`, added `DB_PATH` setting to `config.py` and `.env.example`, implemented SQLite schema setup and CRUD (`init_db`, `get_connection`, `save_trace`, `get_trace`, `list_traces`) in `backend/app/telemetry/`, added unit tests in `backend/tests/test_schemas.py` and `backend/tests/test_telemetry.py`, and updated `ARCHITECTURE.md`, `DECISIONS.md`, `TASKS.md`, and `CHANGELOG.md`.
