# NeuroRoute Frontend

Web UI for inspecting and demonstrating **NeuroRoute** (SpectoV National Hackathon SNH'26, problem `SNH-AI-02`), built with React 18, Vite, Tailwind CSS, React Router, and Recharts.

## Pages

- **Playground (`/`)**: Submit live queries (`POST /query`), inspect estimator features, pathway DAG nodes, confidence gauge/reasons, retrieved passages, elapsed timing/cancellation, or switch to offline Recorded Examples when the backend is unavailable.
- **Compare (`/compare`)**: Run the same prompt sequentially across `always_small`, `always_large`, `fixed_rag`, and `neuroroute_rules` with per-card timers, `Stop`, fastest/fewest-token summary, and transparent error reporting.
- **Dashboard (`/dashboard`)**: Visualize exported benchmark runs from `/data/index.json` and `run_<tag>.json` (accuracy + 95% Wilson intervals, median/P95 latency, mean tokens, category breakdown, route distribution, escalation reasons, and explicit `MOCK` / `LIVE` metadata).
- **Traces (`/traces`)**: Browse live SQLite traces (`GET /traces` filtered by pipeline/limit) or switch cleanly to recorded benchmark examples, then inspect full per-query details (query, features, ordered plans/steps, step errors, confidence reports, escalation trail, final answer, and confidence).
- **About (`/about`)**: Explains `SNH-AI-02`, NeuroRoute's inline SVG routing architecture diagram, plain-language routing mechanics, honest system limitations, documentation map, and credits/disclosures.

## Setup and Scripts

Run all commands from `frontend/`:

```bash
npm install
```

### Development server

```bash
npm run dev
```

Starts Vite on `http://127.0.0.1:5173`. Run the FastAPI backend separately (typically on `http://127.0.0.1:8000`) for live Playground, Compare, and Live Traces requests.

### Production build

```bash
npm run build
npm run preview
```

`npm run build` outputs the bundle into `frontend/dist/`. `DashboardPage` is lazy-loaded and vendor libraries (`react` / `react-router-dom` and `recharts`) are split via `vite.config.js` `manualChunks`.

## Environment Variables

Copy `.env.example` to `.env` inside `frontend/` if you want to customize the backend origin:

```env
VITE_API_BASE=http://127.0.0.1:8000
```

When omitted, `frontend/src/api/client.js` defaults to `http://127.0.0.1:8000`.

## Exporting Recorded Benchmark Data

Static offline runs displayed by the HonestyBanner, Playground Recorded Mode, Dashboard, and Traces Recorded Mode live under `frontend/public/data/` (`index.json` and `run_<run_tag>.json`).

Generate or append an export from an existing benchmark run and SQLite trace database (from the repository root, using the project Python venv):

```powershell
backend\.venv\Scripts\python.exe backend\scripts\export_dashboard_data.py `
  --run-dir backend\eval\results\tuning_v3 `
  --db-path data\tuning_v3.db `
  --out-dir frontend\public\data `
  --label "Tuning v3 (development)"
```

`export_dashboard_data.py` runs strictly offline (no LLM calls), refuses to overwrite an existing `run_<run_tag>.json` file, strips secrets/endpoints, and updates `index.json` non-destructively.

## Notes on UI Behavior

- **Light / Dark Theme**: Toggle in the header persists via `localStorage` (`neuroroute-theme`).
- **Errors & Costs**: Genuine pipeline/verifier errors (such as `malformed verifier output` in `LLM_MOCK=true` mode) are surfaced directly, and placeholder pricing is explicitly reported as unavailable rather than invented.
