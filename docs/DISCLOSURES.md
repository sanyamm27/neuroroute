# Third-Party Disclosures

Disclosure log of third-party models, APIs, datasets, and major libraries used in NeuroRoute.

| Name | Type | Used for | Version/Source |
|------|------|----------|----------------|
| httpx | Python library | Synchronous HTTP client for OpenAI-compatible LLM calls and FastAPI TestClient | 0.29.0 (`https://www.python-httpx.org/`) |
| numpy | Python library | Vector normalization and brute-force dot-product dense retrieval index | 2.4.6 (`https://numpy.org/`) |
| sentence-transformers | Python library | Text embedding model loader and encoder | 6.3.0 (`https://www.sbert.net/`) |
| sentence-transformers/all-MiniLM-L6-v2 | Embedding model | 384-dimensional dense passage and query embeddings | Hugging Face (`sentence-transformers/all-MiniLM-L6-v2`) |
| SQuAD v1.1 (dev set) | Dataset | Local retrieval passage corpus and recall@k evaluation questions | CC BY-SA 4.0, Rajpurkar et al. (`https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json`) |
| NeuroRoute Benchmark (`document_grounded` subset) | Dataset subset | 60 SQuAD v1.1 dev questions (<=6-word answers, excluding seed-42 dev-check IDs) | CC BY-SA 4.0, Rajpurkar et al. (derived via `backend/scripts/build_benchmark.py`) |
| NeuroRoute Benchmark (`calculation` templates) | Synthetic data | 28 `calc_direct` and 12 `calc_word` arithmetic/word-problem items | Template-generated with seed `2026` (`backend/scripts/build_benchmark.py`) |
| NeuroRoute Benchmark (`everyday` & `high_risk`) | Handwritten dataset | 40 everyday QA items and 30 first-person high-risk advice items | Written by AI assistant and reviewed by participant (`data/benchmark/REVIEW_SHEET.md`) |
| Verifier Role Integration (Task 12) | Existing `LLMClient` provider role | Evidence-grounding check via `verifier` role (no new libraries, models, or datasets introduced) | Configured via `LLM_VERIFIER_*` env vars or `MockLLMClient` (`backend/app/confidence/verifier.py`) |
| Escalation Controller (Task 13) | Pure-Python module | Budget accounting and bounded plan upgrades over existing configured LLM/retrieval/tool components (no new third-party dependencies, models, or datasets) | Standard library + existing schemas (`backend/app/escalation/controller.py`) |
| Local Ollama (`llama3.2:3b`) (Task 14A) | Local inference server & LLM | Local OpenAI-compatible `/v1/chat/completions` endpoint configured across `small`/`medium`/`large`/`verifier` roles (no cloud API keys) | Ollama `http://localhost:11434/v1`, model `llama3.2:3b` (`3.2B` Q4_K_M GGUF, single-model mapping) |
| react-router-dom | JavaScript library | Client-side routing across NeuroRoute frontend views (`/`, `/compare`, `/dashboard`, `/traces`, `/about`) | 7.18.7 (`https://reactrouter.com/`) |
| recharts | JavaScript library | Interactive bar charts and Wilson confidence interval error bars on the Benchmark Dashboard page | 3.11.3 (`https://recharts.org/`) |
