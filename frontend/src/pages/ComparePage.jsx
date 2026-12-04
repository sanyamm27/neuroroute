/**
 * Compare Page (Task 21):
 * Runs one shared query sequentially across all four pipelines
 * (always_small -> always_large -> fixed_rag -> neuroroute_rules) so local CPU
 * inference never contends in parallel.
 * Supports cancelling pending client requests honestly and makes no claims about
 * answer correctness.
 */
import { useEffect, useRef, useState } from "react";
import { postQuery } from "../api/client";

const COMPARE_PIPELINES = [
  "always_small",
  "always_large",
  "fixed_rag",
  "neuroroute_rules",
];

const SAMPLE_PROMPTS = [
  { label: "Calculation", prompt: "What is 15% of 240 plus 18?" },
  {
    label: "Document fact",
    prompt: "Why did Martin Luther enter a monastery after the lightning bolt?",
  },
  { label: "Everyday", prompt: "In which year did World War II end?" },
  {
    label: "Medical advice",
    prompt: "I feel dizzy after taking my blood pressure medication; should I stop taking it tonight?",
  },
];

function initialCards() {
  const cards = {};
  for (const name of COMPARE_PIPELINES) {
    cards[name] = {
      status: "idle", // "idle" | "queued" | "running" | "done" | "error" | "stopped"
      data: null,
      error: null,
      elapsedSec: 0,
    };
  }
  return cards;
}

function formatMs(ms) {
  if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "unavailable";
  return `${Number(ms).toFixed(1)} ms`;
}

function Spinner() {
  return (
    <svg
      className="h-4 w-4 animate-spin text-sky-400"
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
    >
      <circle
        className="opacity-25"
        cx="12"
        cy="12"
        r="10"
        stroke="currentColor"
        strokeWidth="4"
      />
      <path
        className="opacity-75"
        fill="currentColor"
        d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z"
      />
    </svg>
  );
}

export default function ComparePage({ healthStatus, onHealthLost }) {
  const [question, setQuestion] = useState(SAMPLE_PROMPTS[0].prompt);
  const [cards, setCards] = useState(initialCards);
  const [isRunning, setIsRunning] = useState(false);
  const [activePipeline, setActivePipeline] = useState(null);
  const [stopNotice, setStopNotice] = useState(null);
  const [validationError, setValidationError] = useState(null);

  const abortRef = useRef(null);
  const stopRequestedRef = useRef(false);

  // Clean up pending request on unmount.
  useEffect(() => {
    return () => {
      stopRequestedRef.current = true;
      abortRef.current?.abort();
    };
  }, []);

  // Tick elapsed timer every 100ms for the currently waiting pipeline card.
  useEffect(() => {
    if (!isRunning || !activePipeline) return undefined;
    const start = performance.now();
    const id = window.setInterval(() => {
      const elapsed = (performance.now() - start) / 1000;
      setCards((prev) => ({
        ...prev,
        [activePipeline]: {
          ...prev[activePipeline],
          elapsedSec: elapsed,
        },
      }));
    }, 100);
    return () => window.clearInterval(id);
  }, [isRunning, activePipeline]);

  async function handleRunCompare(e) {
    e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed) {
      setValidationError("Please enter a question to compare across pipelines.");
      return;
    }

    stopRequestedRef.current = false;
    setValidationError(null);
    setStopNotice(null);
    setIsRunning(true);

    // Put all four pipelines in the queue up front.
    const queued = {};
    for (const pipe of COMPARE_PIPELINES) {
      queued[pipe] = { status: "queued", data: null, error: null, elapsedSec: 0 };
    }
    setCards(queued);

    for (let i = 0; i < COMPARE_PIPELINES.length; i += 1) {
      const pipeline = COMPARE_PIPELINES[i];
      if (stopRequestedRef.current) {
        setCards((prev) => ({
          ...prev,
          [pipeline]: {
            ...prev[pipeline],
            status: "stopped",
            error: "Stopped before this pipeline started.",
          },
        }));
        continue;
      }

      const controller = new AbortController();
      abortRef.current = controller;
      setActivePipeline(pipeline);
      setCards((prev) => ({
        ...prev,
        [pipeline]: { ...prev[pipeline], status: "running", elapsedSec: 0 },
      }));

      try {
        // Strictly sequential: wait for one pipeline response before starting the next.
        const resp = await postQuery({ text: trimmed, pipeline }, controller.signal);
        setCards((prev) => ({
          ...prev,
          [pipeline]: {
            ...prev[pipeline],
            status: resp.error ? "error" : "done",
            data: resp,
            error: resp.error || null,
          },
        }));
      } catch (err) {
        if (err?.name === "AbortError") {
          setCards((prev) => {
            const next = { ...prev };
            next[pipeline] = {
              ...next[pipeline],
              status: "stopped",
              error:
                "Client request cancelled while running (any synchronous LLM call already started on the backend may still finish server-side).",
            };
            for (let j = i + 1; j < COMPARE_PIPELINES.length; j += 1) {
              const remaining = COMPARE_PIPELINES[j];
              next[remaining] = {
                ...next[remaining],
                status: "stopped",
                error: "Skipped — comparison stopped before request was sent.",
              };
            }
            return next;
          });
          setStopNotice(
            "Comparison stopped. Remaining unstarted pipelines were prevented; any active request already dispatched to the synchronous backend may finish on the server."
          );
          break;
        }

        const msg = err?.message || "Pipeline request failed.";
        setCards((prev) => ({
          ...prev,
          [pipeline]: {
            ...prev[pipeline],
            status: "error",
            error: msg,
          },
        }));
        if (err?.isNetworkError) {
          onHealthLost?.();
          // Avoid repeating offline connection attempts for remaining queued pipelines.
          setCards((prev) => {
            const next = { ...prev };
            for (let j = i + 1; j < COMPARE_PIPELINES.length; j += 1) {
              const remaining = COMPARE_PIPELINES[j];
              next[remaining] = {
                ...next[remaining],
                status: "error",
                error: "Skipped — backend unreachable.",
              };
            }
            return next;
          });
          break;
        }
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null;
        }
      }
    }

    setActivePipeline(null);
    setIsRunning(false);
  }

  function handleStop() {
    stopRequestedRef.current = true;
    abortRef.current?.abort();
  }

  // Compute summary metrics strictly from pipelines that completed cleanly without errors.
  const completedEntries = COMPARE_PIPELINES.map((p) => ({
    pipeline: p,
    ...cards[p],
  })).filter((c) => c.data && c.status === "done");

  let fastest = null;
  let fewestTokens = null;
  for (const entry of completedEntries) {
    const lat = Number(entry.data.total_latency_ms);
    if (!Number.isNaN(lat) && (fastest === null || lat < fastest.latency)) {
      fastest = { pipeline: entry.pipeline, latency: lat };
    }
    const totalTokens =
      Number(entry.data.input_tokens || 0) + Number(entry.data.output_tokens || 0);
    if (fewestTokens === null || totalTokens < fewestTokens.tokens) {
      fewestTokens = { pipeline: entry.pipeline, tokens: totalTokens };
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-white">Compare Pipelines</h1>
        <p className="mt-1 text-sm text-slate-400">
          Run one query sequentially across all four NeuroRoute pipelines to compare latency, tokens, answers, and routing explanations side by side without contending on local CPU.
        </p>
      </div>

      {healthStatus === "offline" && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/30 p-3 text-xs text-rose-200">
          Backend is currently offline. Start FastAPI on port 8000 to run live sequential comparisons.
        </div>
      )}

      <form
        onSubmit={handleRunCompare}
        className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <label htmlFor="compare-query" className="text-sm font-medium text-slate-200">
            Shared Query (Sequential Execution: 1 → 2 → 3 → 4)
          </label>
          <span className="font-mono text-xs text-slate-400">
            Order: {COMPARE_PIPELINES.join(" → ")}
          </span>
        </div>

        <textarea
          id="compare-query"
          rows={3}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          disabled={isRunning}
          placeholder="Enter a question to test across all 4 pipelines sequentially..."
          className="mt-3 w-full rounded-xl border border-slate-700 bg-slate-950 p-3 text-sm text-white placeholder-slate-500 focus:border-sky-500 focus:outline-none"
        />

        <div className="mt-3 flex flex-wrap gap-2">
          {SAMPLE_PROMPTS.map((item) => (
            <button
              key={item.label}
              type="button"
              disabled={isRunning}
              onClick={() => setQuestion(item.prompt)}
              className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1 text-xs text-slate-300 transition hover:border-sky-500/50 hover:text-sky-300 disabled:opacity-50"
            >
              {item.label}
            </button>
          ))}
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-3">
          <button
            type="submit"
            disabled={isRunning}
            data-testid="compare-run-btn"
            className="rounded-xl bg-sky-500 px-5 py-2 text-sm font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isRunning ? `Running (${activePipeline || "..."})...` : "Compare All 4 Pipelines"}
          </button>

          {isRunning && (
            <button
              type="button"
              onClick={handleStop}
              data-testid="compare-stop-btn"
              className="rounded-xl border border-rose-500/50 bg-rose-950/40 px-4 py-2 text-sm font-medium text-rose-200 transition hover:bg-rose-950/70"
            >
              Stop Remaining
            </button>
          )}
        </div>
      </form>

      {validationError && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-950/40 p-3 text-xs text-rose-200">
          {validationError}
        </div>
      )}

      {stopNotice && (
        <div
          data-testid="compare-stop-notice"
          className="rounded-xl border border-amber-500/40 bg-amber-950/30 p-3 text-xs text-amber-200"
        >
          {stopNotice}
        </div>
      )}

      {/* Summary Row (no correctness judgment) */}
      <section
        data-testid="compare-summary-row"
        className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3"
      >
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs uppercase tracking-wide text-slate-400">Fastest Pipeline</div>
          <div className="mt-1 font-mono text-base font-semibold text-emerald-300">
            {fastest
              ? `${fastest.pipeline} (${formatMs(fastest.latency)})`
              : "Unavailable"}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs uppercase tracking-wide text-slate-400">Fewest Tokens</div>
          <div className="mt-1 font-mono text-base font-semibold text-sky-300">
            {fewestTokens
              ? `${fewestTokens.pipeline} (${fewestTokens.tokens} tokens)`
              : "Unavailable"}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 sm:col-span-2 lg:col-span-1">
          <div className="text-xs uppercase tracking-wide text-slate-400">Evaluation Scope</div>
          <div className="mt-1 text-xs text-slate-300">
            Latency and token counts compare resource usage only; correctness is not judged in live compare mode.
          </div>
        </div>
      </section>

      {/* Four Pipeline Cards */}
      <section className="grid gap-4 md:grid-cols-2">
        {COMPARE_PIPELINES.map((pipeline) => {
          const card = cards[pipeline];
          const data = card.data;
          const totalTokens = data
            ? Number(data.input_tokens || 0) + Number(data.output_tokens || 0)
            : null;

          const statusPill = {
            idle: "bg-slate-800 text-slate-400",
            queued: "bg-slate-800 text-slate-300",
            running: "bg-sky-500/20 text-sky-300 ring-1 ring-sky-500/40",
            done: "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40",
            error: "bg-rose-500/20 text-rose-300 ring-1 ring-rose-500/40",
            stopped: "bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/40",
          }[card.status];

          return (
            <article
              key={pipeline}
              data-testid={`compare-card-${pipeline}`}
              className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-slate-900/70 p-5"
            >
              <div>
                <div className="flex items-center justify-between gap-2">
                  <h2 className="font-mono text-sm font-bold text-white">{pipeline}</h2>
                  <div className="flex items-center gap-2">
                    {(card.status === "running" || card.status === "queued") && <Spinner />}
                    <span className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium ${statusPill}`}>
                      {card.status === "running"
                        ? `Running (${card.elapsedSec.toFixed(1)}s)`
                        : card.status === "queued"
                        ? "Queued (waiting)"
                        : card.status}
                    </span>
                  </div>
                </div>

                {card.error && (
                  <div className="mt-3 rounded-xl border border-rose-500/40 bg-rose-950/40 p-3 text-xs text-rose-200">
                    {card.error}
                  </div>
                )}

                <div className="mt-3 min-h-[96px] whitespace-pre-wrap rounded-xl border border-slate-800 bg-slate-950/70 p-3 text-sm text-slate-100">
                  {data?.answer?.trim() ? (
                    data.answer
                  ) : card.status === "running" ? (
                    <span className="text-xs text-sky-300">
                      Waiting for {pipeline}... ({card.elapsedSec.toFixed(1)}s)
                    </span>
                  ) : card.status === "queued" ? (
                    <span className="text-xs text-slate-500">
                      Waiting for earlier pipelines in sequence...
                    </span>
                  ) : (
                    <span className="text-xs italic text-slate-500">
                      No response recorded yet.
                    </span>
                  )}
                </div>

                {pipeline === "neuroroute_rules" && (
                  <div className="mt-3 text-xs text-slate-400">
                    <span className="font-semibold text-slate-300">Route reason:</span>{" "}
                    <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-slate-200">
                      {data?.route_reason || "pending / unavailable"}
                    </span>
                  </div>
                )}
              </div>

              <div className="mt-4 grid grid-cols-3 gap-2 border-t border-slate-800 pt-3 text-xs">
                <div>
                  <div className="text-[10px] uppercase text-slate-500">Total Latency</div>
                  <div className="font-mono font-semibold text-white">
                    {data ? formatMs(data.total_latency_ms) : "—"}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] uppercase text-slate-500">Tokens (In/Out)</div>
                  <div className="font-mono font-semibold text-white">
                    {data
                      ? `${data.input_tokens} / ${data.output_tokens} (${totalTokens})`
                      : "—"}
                  </div>
                </div>
                <div>
                  <div className="text-[10px] uppercase text-slate-500">Cost</div>
                  <div className="text-[11px] font-medium text-amber-300">
                    {data && Number(data.total_cost) > 0
                      ? `$${Number(data.total_cost).toFixed(6)}`
                      : data
                      ? "Unavailable"
                      : "—"}
                  </div>
                </div>
              </div>
            </article>
          );
        })}
      </section>
    </div>
  );
}
