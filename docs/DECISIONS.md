# Architecture & Design Decisions

| Date | Decision | Reason |
|------|----------|--------|
| 2026-12-01 | Use Python 3.11+ with FastAPI and Pydantic for the backend | Single language across backend API, ML/estimator, and evaluation scripts; native async support and clean schema validation. |
| 2026-12-01 | Use React + Vite + Tailwind CSS for the frontend | Fast local development and full UI control for live pathway visualization, compare mode, and telemetry dashboards. |
| 2026-12-01 | Use SQLite for telemetry and trace storage | Zero-setup, file-based persistence that is easy to inspect, back up, and query from evaluation scripts. |
| 2026-12-01 | Use a notional per-token cost price table alongside real measured latency | Free-tier or local models report zero monetary cost; a documented notional price table enables fair cost comparison across model sizes. |
