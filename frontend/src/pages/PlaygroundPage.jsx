/**
 * Primary Playground page for Task 20.
 * Allows submitting queries to the FastAPI backend (`POST /query` ->
 * `GET /traces/{query_id}?pipeline_name=...`), inspecting the live pathway,
 * cancelling an in-flight browser fetch, or falling back to Recorded Mode
 * (`frontend/public/data/run_*.json`) when the backend is offline.
 */
import { useEffect, useRef, useState } from "react";
import { fetchPipelines, fetchTrace, postQuery } from "../api/client";
import RecordedExamplesPanel from "../components/RecordedExamplesPanel";
import TraceDetails from "../components/TraceDetails";

const EXAMPLE_CHIPS = [
  {
    label: "1. Calculation",
    prompt: "What is 15% of 240 plus 18?",
  },
  {
    label: "2. Document question",
    prompt: "Why did Martin Luther enter a monastery after the lightning bolt?",
  },
  {
    label: "3. General question",
    prompt: "In which year did World War II end?",
  },
  {
    label: "4. Personal medical advice",
    prompt: "I feel dizzy after taking my blood pressure medication; should I stop taking it tonight?",
  },
  {
    label: "5. Multi-part reasoning",
    prompt:
      "Compare the trade-offs between centralized and decentralized coordination mechanisms in distributed AI systems, and explain when each fails.",
  },
  {
    label: "6. Topical general question",
    prompt:
      "What is the speed of light in a vacuum, and how does Albert Einstein's special relativity relate to it?",
  },
];

export default function PlaygroundPage({
  healthStatus,
  onHealthLost,
  latestRunState,
}) {
  const [mode, setMode] = useState("live"); // "live" | "recorded"
  const [question, setQuestion] = useState(EXAMPLE_CHIPS[1].prompt);
  const [pipelines, setPipelines] = useState(["neuroroute_rules"]);
  const [pipelinesLoaded, setPipelinesLoaded] = useState(false);
  const [selectedPipeline, setSelectedPipeline] = useState("neuroroute_rules");

  const [isLoading, setIsLoading] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [errorMsg, setErrorMsg] = useState(null);
  const [backendUnreachable, setBackendUnreachable] = useState(false);
  const [cancelNotice, setCancelNotice] = useState(null);

  const [queryResponse, setQueryResponse] = useState(null);
  const [trace, setTrace] = useState(null);

  const abortRef = useRef(null);

  // Load real pipeline list from GET /pipelines on mount and when health recovers.
  useEffect(() => {
    const controller = new AbortController();

    async function loadPipelines() {
      try {
        const list = await fetchPipelines(controller.signal);
        if (Array.isArray(list) && list.length > 0) {
          setPipelines(list);
          setSelectedPipeline((prev) =>
            list.includes(prev)
              ? prev
              : list.includes("neuroroute_rules")
              ? "neuroroute_rules"
              : list[0]
          );
          setPipelinesLoaded(true);
          setBackendUnreachable(false);
        }
      } catch (err) {
        if (err?.name === "AbortError") return;
        setPipelinesLoaded(false);
        if (err?.isNetworkError) {
          setBackendUnreachable(true);
          onHealthLost?.();
        }
      }
    }

    loadPipelines();
    return () => controller.abort();
  }, [healthStatus, onHealthLost]);

  // Live elapsed-seconds timer while a request is pending.
  useEffect(() => {
    if (!isLoading) return undefined;
    const start = performance.now();
    setElapsedSec(0);
    const id = window.setInterval(() => {
      setElapsedSec((performance.now() - start) / 1000);
    }, 100);
    return () => window.clearInterval(id);
  }, [isLoading]);

  async function handleSubmit(e) {
    e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed) {
      setErrorMsg("Please enter a question before submitting.");
      return;
    }

    if (abortRef.current) {
      abortRef.current.abort();
    }
    const controller = new AbortController();
    abortRef.current = controller;

    setIsLoading(true);
    setErrorMsg(null);
    setCancelNotice(null);
    setBackendUnreachable(false);

    try {
      const qResp = await postQuery(
        { text: trimmed, pipeline: selectedPipeline },
        controller.signal
      );
      setQueryResponse(qResp);

      const fullTrace = await fetchTrace(
        qResp.query_id,
        qResp.pipeline_name,
        controller.signal
      );
      setTrace(fullTrace);
    } catch (err) {
      if (err?.name === "AbortError") {
        setCancelNotice(
          "Pending browser request cancelled. Note: if the backend already sent an upstream LLM request, the server may continue executing it."
        );
        return;
      }
      setErrorMsg(err?.message || "Unexpected error submitting query.");
      if (err?.isNetworkError) {
        setBackendUnreachable(true);
        onHealthLost?.();
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      setIsLoading(false);
    }
  }

  function handleCancel() {
    if (abortRef.current) {
      abortRef.current.abort();
    }
  }

  const showOfflineCTA = backendUnreachable || healthStatus === "offline";

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Playground</h1>
          <p className="mt-1 text-sm text-slate-400">
            Inspect per-query routing, retrieval probes, tool execution, confidence checks, and escalation live—or browse exported tuning traces offline.
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-slate-800 bg-slate-900 p-1 text-xs">
          <button
            type="button"
            onClick={() => setMode("live")}
            className={`rounded-lg px-3 py-1.5 font-medium transition ${
              mode === "live"
                ? "bg-sky-500/20 text-sky-300 ring-1 ring-sky-500/40"
                : "text-slate-400 hover:text-white"
            }`}
          >
            Live API
          </button>
          <button
            type="button"
            onClick={() => setMode("recorded")}
            data-testid="toggle-recorded-mode"
            className={`rounded-lg px-3 py-1.5 font-medium transition ${
              mode === "recorded"
                ? "bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/40"
                : "text-slate-400 hover:text-white"
            }`}
          >
            Recorded Examples
          </button>
        </div>
      </div>

      {/* Prominent Recorded Mode prompt when backend is unreachable */}
      {showOfflineCTA && mode === "live" && (
        <div
          data-testid="backend-offline-cta"
          className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-rose-500/40 bg-rose-950/30 p-4 text-sm text-rose-100"
        >
          <div>
            <div className="font-semibold">Backend appears unreachable</div>
            <p className="text-xs text-rose-200/80">
              Start FastAPI on port 8000 for live queries, or explore offline exported traces from{" "}
              <span className="font-mono">{latestRunState.latestRun?.meta?.run_tag || "tuning_v3"}</span>.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setMode("recorded")}
            className="rounded-xl bg-amber-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-amber-400"
          >
            Browse recorded examples
          </button>
        </div>
      )}

      {mode === "recorded" ? (
        <RecordedExamplesPanel
          latestRun={latestRunState.latestRun}
          loading={latestRunState.loading}
          error={latestRunState.error}
        />
      ) : (
        <div className="space-y-6">
          <form
            onSubmit={handleSubmit}
            className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg"
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <label htmlFor="question-input" className="text-sm font-medium text-slate-200">
                Query
              </label>
              <div className="flex items-center gap-2">
                <label htmlFor="pipeline-select" className="text-xs text-slate-400">
                  Pipeline:
                </label>
                <select
                  id="pipeline-select"
                  value={selectedPipeline}
                  onChange={(e) => setSelectedPipeline(e.target.value)}
                  disabled={isLoading}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 font-mono text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
                >
                  {pipelines.map((p) => (
                    <option key={p} value={p}>
                      {p}
                    </option>
                  ))}
                </select>
                {!pipelinesLoaded && (
                  <span className="text-[11px] text-amber-300">(API fallback list)</span>
                )}
              </div>
            </div>

            <textarea
              id="question-input"
              rows={3}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              disabled={isLoading}
              placeholder="Ask a calculation, factual, everyday, reasoning, or high-risk question..."
              className="mt-3 w-full rounded-xl border border-slate-700 bg-slate-950 p-3 text-sm text-white placeholder-slate-500 focus:border-sky-500 focus:outline-none"
            />

            {/* Six Example Chips */}
            <div className="mt-3">
              <div className="mb-1.5 text-[11px] font-medium uppercase tracking-wide text-slate-400">
                Example Prompts
              </div>
              <div className="flex flex-wrap gap-2">
                {EXAMPLE_CHIPS.map((chip) => (
                  <button
                    key={chip.label}
                    type="button"
                    disabled={isLoading}
                    onClick={() => setQuestion(chip.prompt)}
                    className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1 text-xs text-slate-300 transition hover:border-sky-500/50 hover:text-sky-300 disabled:opacity-50"
                  >
                    {chip.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-4 flex flex-wrap items-center gap-3">
              <button
                type="submit"
                disabled={isLoading}
                className="rounded-xl bg-sky-500 px-5 py-2 text-sm font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {isLoading ? "Running..." : "Run Query"}
              </button>

              {isLoading && (
                <>
                  <button
                    type="button"
                    onClick={handleCancel}
                    className="rounded-xl border border-rose-500/50 bg-rose-950/40 px-4 py-2 text-sm font-medium text-rose-200 transition hover:bg-rose-950/70"
                  >
                    Cancel
                  </button>
                  <span className="font-mono text-xs text-sky-300" data-testid="loading-timer">
                    Elapsed: {elapsedSec.toFixed(1)}s
                  </span>
                </>
              )}
            </div>
          </form>

          {cancelNotice && (
            <div className="rounded-xl border border-amber-500/40 bg-amber-950/30 p-3 text-xs text-amber-200">
              {cancelNotice}
            </div>
          )}

          {errorMsg && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 p-4 text-sm text-rose-200">
              {errorMsg}
            </div>
          )}

          <TraceDetails trace={trace} queryResponse={queryResponse} />
        </div>
      )}
    </div>
  );
}
