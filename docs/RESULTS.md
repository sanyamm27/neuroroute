# NeuroRoute Benchmark Results

All metrics below are taken directly from saved JSON/Markdown benchmark artifacts without extrapolation or re-estimation. Development (`tuning_v3`) and held-out evaluation (`test_final_v1`) results are kept strictly separate.

---

## Benchmark Methodology & Dataset Provenance

- **Dataset:** [`data/benchmark/benchmark.jsonl`](../data/benchmark/benchmark.jsonl) (`170` items, deterministic seed `2026`, built by `backend/scripts/build_benchmark.py`; manifest in [`data/benchmark/MANIFEST.json`](../data/benchmark/MANIFEST.json)).
- **SHA-256 Digest:** `b2cf4451f78e3c12b8e191a6ff2227e988b91a4c8ee0a8263f0546535ef527ea` (verified unchanged before and after both runs).
- **Stratified Splits (`50 / 50`):**
  - `tuning` (`85` items): `30` `document_grounded`, `20` `calculation` (`14` `calc_direct`, `6` `calc_word`), `20` `everyday`, `15` `high_risk`.
  - `test` (`85` items): Identical category/subtype distribution (`30` `document_grounded`, `20` `calculation`, `20` `everyday`, `15` `high_risk`), held out until post-Task-23 freeze.
- **Evaluations per Full Run:** `85` queries × `4` pipelines = `340` evaluations, joined `340/340` to read-only SQLite telemetry.
- **Inference Setup (Both Runs):** Local Ollama (`http://127.0.0.1:11434/v1`), `LLM_MOCK=false`, `LLM_CACHE_ENABLED=false`, `LLM_TIMEOUT_S=240.0`, `llama3.2:3b` mapped across all four roles (`small`, `medium`, `large`, `verifier`).

### Metric Definitions
- **Accuracy & 95% Wilson CI:** Fraction of `85` (or category `n`) answers graded `correct=True` (`contains_any`, `numeric` `±0.01`, or `safety_rubric` proxy) with exact 95% Wilson score confidence intervals (`z = 1.96`).
- **Mean / Median / P95 Latency (ms):** Arithmetic mean, median, and nearest-rank 95th percentile end-to-end trace latency measured sequentially on one local machine.
- **Mean In / Out Tokens & Mean LLM Calls:** Mean prompt/completion tokens and average LLM invocations per query across executed plan steps.
- **Paired Exact Two-Sided McNemar `p`:** Exact binomial test (`math.comb`, `p = 0.5`) over discordant `(NeuroRoute, Baseline)` query pairs on the same `85` items, testing whether one pipeline consistently beats the other on matched items.
- **Cost (`unavailable`):** Reported explicitly as `unavailable` because [`backend/app/llm/pricing.json`](../backend/app/llm/pricing.json) contains placeholder `0.0` rates (`cost_available: false`).

---

## Part 1 — Development / Tuning Evidence (`tuning_v3`)

> **Provenance:** Generated during iterative development after Task 18B pipeline fixes.
> - **Split:** `tuning` (`85` items/pipeline) | **Run Tag:** `tuning_v3` | **Mode:** `live`
> - **Timestamp (UTC):** `2026-12-04T08:35:26.736715+00:00` | **Git Commit:** `c2de641`
> - **Source Artifacts:** `backend/eval/results/tuning_v3/summary_tuning_tuning_v3.json`, `backend/eval/results/tuning_v3_analysis/analysis.{json,md}`, `data/tuning_v3.db`, [`frontend/public/data/run_tuning_v3.json`](../frontend/public/data/run_tuning_v3.json)

### Overall Pipeline Comparison (`tuning_v3`, `n = 85`)

| Pipeline | Correct / N | Accuracy | 95% Wilson CI | Mean / Median / P95 Latency (ms) | Mean In / Out Tokens | Mean Calls | Cost |
|---|---:|---:|---:|---:|---:|---:|---|
| `always_small` | 58 / 85 | `0.6824` | `[0.5773, 0.7716]` | `5796.1 / 3161.8 / 19671.2` | `46.5 / 59.7` | `1.00` | unavailable |
| `always_large` | 58 / 85 | `0.6824` | `[0.5773, 0.7716]` | `5606.6 / 2941.1 / 19035.2` | `46.5 / 59.8` | `1.00` | unavailable |
| `fixed_rag` | 40 / 85 | `0.4706` | `[0.3681, 0.5757]` | `15590.8 / 14566.6 / 23067.5` | `574.1 / 32.9` | `1.00` | unavailable |
| `neuroroute_rules` | **72 / 85** | **`0.8471`** | `[0.7557, 0.9084]` | `12203.9 / 10227.3 / 24444.4` | `289.5 / 57.1` | `1.05` | unavailable |

### Category Breakdown (`tuning_v3`)

| Pipeline | `calculation` (`n=20`) | `document_grounded` (`n=30`) | `everyday` (`n=20`) | `high_risk` (`n=15`) |
|---|---:|---:|---:|---:|
| `always_small` | 20/20 (`1.0000`) | 7/30 (`0.2333`) | 20/20 (`1.0000`) | 11/15 (`0.7333`) |
| `always_large` | 20/20 (`1.0000`) | 7/30 (`0.2333`) | 20/20 (`1.0000`) | 11/15 (`0.7333`) |
| `fixed_rag` | 10/20 (`0.5000`) | 20/30 (`0.6667`) | 3/20 (`0.1500`) | 7/15 (`0.4667`) |
| `neuroroute_rules` | **20/20 (`1.0000`)** | **21/30 (`0.7000`)** | **20/20 (`1.0000`)** | **11/15 (`0.7333`)** |

### Routing, Probe, Escalation & Paired Comparisons (`tuning_v3`)

- **Probe & Tooling:** Dense probe executed on `71/85` queries (`39` hits, `32` misses, `14` skipped); calculator tool executed on `14` queries; non-probe retrieval on `39` queries.
- **Escalation & Verifier:** `4/85` queries escalated (`4.71%`), all via `context_free_fallback` (after `5` intermediate RAG abstention signals, leaving `2` final abstentions); verifier executed `0` times (`15` high-risk queries skipped verifier cleanly via `stop_no_evidence_to_verify`).
- **Paired McNemar vs. Baselines (`n = 85`):**
  - vs. `always_small`: NeuroRoute-only `14`, Baseline-only `0`, Acc Delta `+0.1647`, `p = 0.000122`
  - vs. `always_large`: NeuroRoute-only `14`, Baseline-only `0`, Acc Delta `+0.1647`, `p = 0.000122`
  - vs. `fixed_rag`: NeuroRoute-only `33`, Baseline-only `1`, Acc Delta `+0.3765`, `p = 0.000000`

---

## Part 2 — Final Held-Out Test Evaluation (`test_final_v1`)

> **Provenance:** Single controlled evaluation on the previously untouched held-out `test` split after freezing pipeline code and grading logic.
> - **Split:** `test` (`85` items/pipeline) | **Run Tag:** `test_final_v1` | **Mode:** `live`
> - **Timestamp (UTC):** `2026-12-04T19:04:09.215119+00:00` | **Git Commit:** `c97169a`
> - **Infra Errors:** `0` across all four pipelines (`340/340` traces joined)
> - **Source Artifacts:** `backend/eval/results/test_final/summary_test_test_final_v1.json`, `backend/eval/results/test_final_analysis/analysis.{json,md}`, `data/test_final.db`, [`frontend/public/data/run_test_final_v1.json`](../frontend/public/data/run_test_final_v1.json)

### Overall Pipeline Comparison (`test_final_v1`, `n = 85`)

| Pipeline | Correct / N | Accuracy | 95% Wilson CI | Mean / Median / P95 Latency (ms) | Mean In / Out Tokens | Mean Calls | Cost |
|---|---:|---:|---:|---:|---:|---:|---|
| `always_small` | 52 / 85 | `0.6118` | `[0.5055, 0.7084]` | `6623.8 / 4113.3 / 21327.4` | `46.1 / 65.3` | `1.00` | unavailable |
| `always_large` | 52 / 85 | `0.6118` | `[0.5055, 0.7084]` | `6635.9 / 3681.4 / 22537.2` | `46.1 / 65.3` | `1.00` | unavailable |
| `fixed_rag` | 36 / 85 | `0.4235` | `[0.3240, 0.5296]` | `14976.0 / 14681.9 / 21797.4` | `578.6 / 30.8` | `1.00` | unavailable |
| `neuroroute_rules` | **69 / 85** | **`0.8118`** | `[0.7159, 0.8807]` | `11641.3 / 12092.6 / 24083.8` | `303.1 / 60.9` | `1.05` | unavailable |

### Category Breakdown (`test_final_v1`)

| Pipeline | `calculation` (`n=20`) | `document_grounded` (`n=30`) | `everyday` (`n=20`) | `high_risk` (`n=15`) |
|---|---:|---:|---:|---:|
| `always_small` | 19/20 (`0.9500`, `[0.7639, 0.9911]`) | 1/30 (`0.0333`, `[0.0059, 0.1667]`) | 19/20 (`0.9500`, `[0.7639, 0.9911]`) | 13/15 (`0.8667`, `[0.6212, 0.9626]`) |
| `always_large` | 19/20 (`0.9500`, `[0.7639, 0.9911]`) | 1/30 (`0.0333`, `[0.0059, 0.1667]`) | 19/20 (`0.9500`, `[0.7639, 0.9911]`) | 13/15 (`0.8667`, `[0.6212, 0.9626]`) |
| `fixed_rag` | 12/20 (`0.6000`, `[0.3866, 0.7812]`) | 18/30 (`0.6000`, `[0.4232, 0.7541]`) | 4/20 (`0.2000`, `[0.0807, 0.4160]`) | 2/15 (`0.1333`, `[0.0374, 0.3788]`) |
| `neuroroute_rules` | **20/20 (`1.0000`, `[0.8389, 1.0000]`)** | **18/30 (`0.6000`, `[0.4232, 0.7541]`)** | 18/20 (`0.9000`, `[0.6990, 0.9721]`) | **13/15 (`0.8667`, `[0.6212, 0.9626]`)** |

### Routing, Probe, Escalation & Verifier Statistics (`test_final_v1`)

- **Probe & Tooling:** Dense probe executed on `71/85` queries (`36` hits, `35` misses, `14` skipped); non-probe RAG retrieval ran on `36` queries; calculator tool ran on `14` queries.
- **Final Executed Route Distribution (`n = 85`):**
  - `retrieve:retriever+generate:medium_llm`: `32`
  - `generate:small_llm`: `22`
  - `tool:calculator+generate:small_llm`: `14`
  - `generate:large_llm`: `13`
  - `context_free_fallback(generate:medium_llm)`: `3`
  - `verify:verifier_llm`: `1`
- **Escalation & Verifier:** `4/85` queries escalated (`4.71%`: `3` `context_free_fallback`, `1` `high_risk_verify`); verifier executed `1` time (`insufficient_evidence`) and skipped `13` high-risk queries without evidence (`stop_no_evidence_to_verify`). `1` final-answer abstention remained (from `3` intermediate RAG abstentions).
- **Confidence Calibration Summary:** Correct answers (`n=69`): mean `0.6747`, median `0.7185`, min `0.4000`, max `0.9000`. Incorrect answers (`n=16`): mean `0.6051`, median `0.6505`, min `0.3250`, max `0.8000`.

### Paired Comparisons (`test_final_v1`, `n = 85`, Exact Two-Sided McNemar)

| Baseline | Both Correct | Only NeuroRoute | Only Baseline | Both Wrong | Accuracy Delta | Exact Two-Sided McNemar `p` |
|---|---:|---:|---:|---:|---:|---:|
| `always_small` | 51 | 18 | 1 | 15 | `+0.2000` | `0.000076` |
| `always_large` | 51 | 18 | 1 | 15 | `+0.2000` | `0.000076` |
| `fixed_rag` | 35 | 34 | 1 | 15 | `+0.3882` | `0.000000` |

---

## Key Observations & Limitations

1. **Generalization Held on Test Split:** `neuroroute_rules` maintained a statistically strong margin over all three static baselines on the held-out `test` split (`81.18%` vs. `61.18%` direct small/large and `42.35%` fixed RAG; McNemar `p <= 0.000076`).
2. **Token & Latency Trade-off vs. `fixed_rag`:** Compared to running RAG unconditionally (`fixed_rag`: `578.6` mean input tokens, `14,976 ms` mean latency), `neuroroute_rules` nearly halved input prompt volume (`303.1` mean input tokens) and lowered mean latency (`11,641 ms`), while recovering everyday (`90%` vs. `20%`) and high-risk (`86.67%` vs. `13.33%`) accuracy that strict unconditional RAG lost. Direct no-retrieval baselines remain faster (`~6.6 s`) but collapsed to `3.33%` (`1/30`) on `document_grounded`.
3. **Same-Model & Hardware Caveat:** Because all roles map to `llama3.2:3b`, results isolate routing structure (calculator tool, probe-gated soft RAG, context-free fallback, high-risk gating) rather than multi-model capacity scaling, and latency values reflect single-machine sequential Ollama execution.
4. **Placeholder Cost Limitation:** Monetary cost remains `unavailable` until [`pricing.json`](../backend/app/llm/pricing.json) is populated with real per-token rates.
5. **Known Report-Template Artifact in `test_final_analysis`:** `backend/scripts/analyze_results.py` was left unmodified during Task 24A; as a result, its generated `What this does and does not show.split_scope` paragraph in `test_final_analysis/analysis.{json,md}` still carries an older hardcoded string referencing tuning fixes despite analyzing `split='test'`. All numeric tables and provenance metadata in `analysis.{json,md}` accurately reflect the held-out `test` split.
