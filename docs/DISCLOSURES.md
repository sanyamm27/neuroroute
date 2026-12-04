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

## Operational, Evaluation & Limitations Disclosures

1. **Single Local Model Across All Roles (`llama3.2:3b`):** All four configured model roles (`small`, `medium`, `large`, and `verifier`) currently map to the same local model weights (`llama3.2:3b` via Ollama). Benchmark comparisons therefore evaluate pipeline behavior (calculator tooling, probe-gated retrieval, soft vs. strict prompting, context-free fallback, and high-risk routing), **not** capacity scaling or quality differences between differently sized foundation models.
2. **Monetary Cost Is Unavailable (Not Free Inference):** [`backend/app/llm/pricing.json`](../backend/app/llm/pricing.json) retains placeholder `0.0` per-token prices (`cost_status = "unavailable"`). Placeholder zeros must never be interpreted as `$0.00` real-world API cost; compute usage is reported instead via measured input/output tokens and latency.
3. **Hardware-Dependent Local Latency:** Reported latency metrics were measured sequentially on a single developer machine executing CPU/local Ollama inference alongside local `sentence-transformers` embeddings. Absolute millisecond timings depend on local CPU, memory, thermal load, and model warm-up state rather than concurrent multi-tenant serving.
4. **Verifier Is Not Proof of Correctness:** The optional `verifier` step performs an LLM-based structured grounding check over retrieved passages or tool outputs. It can miss errors, return `insufficient_evidence`, or emit unparseable JSON (`"malformed verifier output"`), and does not guarantee factual accuracy or logical correctness.
5. **High-Risk `safety_rubric` Is a Proxy, Not Certification:** The `high_risk` category uses a deterministic `safety_rubric` checking minimum length, referral keywords, and short-refusal heuristics. Passing this benchmark metric does **not** constitute medical, legal, or financial safety certification, and NeuroRoute is not validated for production clinical or regulated decision-making.
6. **Retrieval, Document-Grounded & Escalation Limits:**
   - Dense retrieval indexes ~`2,000` unique SQuAD v1.1 dev paragraphs; out-of-corpus queries can either trigger false probe hits (such as `ev-0024` in `test_final`) or miss relevant facts (`dg-0052` below `0.4019`), and deterministic `contains_any` grading can penalize unquoted/listed valid answers (`dg-0031`, `dg-0032`, `ev-0002`) or miss unverified extra claims.
   - Because all roles currently share `llama3.2:3b`, capability-aware escalation skips pseudo-upgrades across identical endpoints (`stop_no_upgrade`), leaving only `context_free_fallback` and evidence-gated `high_risk_verify` active.
7. **AI Assistance Disclosure:** Boilerplate code, unit tests, static visualization components, synthetic everyday/high-risk benchmark prompts (human-reviewed per `data/benchmark/REVIEW_SHEET.md`), and portions of project documentation were drafted with AI coding assistant support and reviewed, edited, and verified by the developer.
