/**
 * Recorded Mode browser for PlaygroundPage.
 * Displays traces exported into frontend/public/data/run_<tag>.json when the
 * backend is offline (or when the user opts to browse recorded runs).
 * Every recorded view explicitly renders a RECORDED badge, run_tag, and date.
 */
import { useState } from "react";
import PipelineFlowGraph from "./PipelineFlowGraph";

function formatDate(isoStr) {
  if (!isoStr) return "unknown date";
  const d = new Date(isoStr);
  return Number.isNaN(d.getTime()) ? String(isoStr) : d.toISOString().replace("T", " ").slice(0, 19) + " UTC";
}

export default function RecordedExamplesPanel({ latestRun, loading, error }) {
  const examples = latestRun?.examples || [];
  const meta = latestRun?.meta || {};
  const [selectedId, setSelectedId] = useState(null);

  if (loading) {
    return (
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 text-sm text-slate-300">
        Loading recorded examples...
      </div>
    );
  }

  if (error || !latestRun) {
    return (
      <div className="rounded-2xl border border-rose-500/40 bg-rose-950/30 p-6 text-sm text-rose-200">
        Unable to load recorded examples{error ? `: ${error}` : "."}
      </div>
    );
  }

  const active =
    examples.find((ex) => ex.item_id === selectedId) || examples[0] || null;

  const totalLatency = (active?.plans || [])
    .flatMap((p) => p.steps || [])
    .reduce((acc, s) => acc + (Number(s.latency_ms) || 0), 0);
  const totalIn = (active?.plans || [])
    .flatMap((p) => p.steps || [])
    .reduce((acc, s) => acc + (Number(s.input_tokens) || 0), 0);
  const totalOut = (active?.plans || [])
    .flatMap((p) => p.steps || [])
    .reduce((acc, s) => acc + (Number(s.output_tokens) || 0), 0);

  return (
    <div className="space-y-5" data-testid="recorded-mode-panel">
      {/* Explicit RECORDED provenance header */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/40 bg-amber-950/30 px-4 py-3 text-xs text-amber-100">
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded bg-amber-500 px-2 py-0.5 font-bold uppercase tracking-wider text-slate-950">
            RECORDED
          </span>
          <span>
            Showing offline exported examples from run{" "}
            <strong className="font-mono text-white">{meta.run_tag || "unknown"}</strong>
          </span>
          <span className="text-amber-300/80">
            ({meta.split || "unknown"} split • mode: {meta.execution_mode || "unknown"})
          </span>
        </div>
        <div className="font-mono text-amber-200/90">
          Date: {formatDate(meta.date)}
        </div>
      </div>

      {examples.length === 0 ? (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-6 text-sm text-slate-400">
          No recorded examples found in {meta.run_tag || "exported run"}.
        </div>
      ) : (
        <div className="grid gap-5 lg:grid-cols-12">
          {/* Example selector list */}
          <aside className="space-y-2 lg:col-span-4">
            <div className="text-xs font-semibold uppercase tracking-wide text-slate-400">
              Recorded Examples ({examples.length})
            </div>
            <div className="space-y-1.5">
              {examples.map((ex) => {
                const isSelected = active?.item_id === ex.item_id;
                return (
                  <button
                    key={ex.item_id}
                    type="button"
                    onClick={() => setSelectedId(ex.item_id)}
                    className={`w-full rounded-xl border p-3 text-left text-xs transition ${
                      isSelected
                        ? "border-sky-500/60 bg-sky-950/40 text-white"
                        : "border-slate-800 bg-slate-900/60 text-slate-300 hover:border-slate-700 hover:bg-slate-900"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono font-semibold text-sky-300">
                        {ex.item_id}
                      </span>
                      <div className="flex items-center gap-1.5">
                        <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
                          {ex.category}
                        </span>
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                            ex.correct
                              ? "bg-emerald-500/20 text-emerald-300"
                              : "bg-rose-500/20 text-rose-300"
                          }`}
                        >
                          {ex.correct ? "correct" : "incorrect"}
                        </span>
                      </div>
                    </div>
                    <div className="mt-1 line-clamp-2 text-slate-300">
                      {ex.question}
                    </div>
                  </button>
                );
              })}
            </div>
          </aside>

          {/* Selected recorded trace details */}
          {active && (
            <div className="space-y-5 lg:col-span-8">
              <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded bg-amber-500/20 px-2 py-0.5 font-semibold text-amber-300 ring-1 ring-amber-500/40">
                      RECORDED ({meta.run_tag})
                    </span>
                    <span className="font-mono text-slate-400">{active.item_id}</span>
                    <span className="rounded bg-slate-800 px-2 py-0.5 text-slate-300">
                      slot: {active.selection_slot}
                    </span>
                  </div>
                  <span className="font-mono text-slate-400">
                    {formatDate(meta.date)}
                  </span>
                </div>

                <h3 className="mt-3 text-base font-semibold text-white">
                  {active.question}
                </h3>

                <div className="mt-3 rounded-xl border border-slate-800 bg-slate-950/70 p-4 text-sm text-slate-100">
                  {active.answer_excerpt}
                </div>

                <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-slate-400">
                  <span className="font-semibold text-slate-300">Route reason:</span>
                  <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-slate-200">
                    {active.route_reason || "unavailable"}
                  </span>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                  <div className="text-[11px] uppercase text-slate-400">Step Latency Sum</div>
                  <div className="mt-1 font-mono text-sm font-semibold text-white">
                    {totalLatency.toFixed(1)} ms
                  </div>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                  <div className="text-[11px] uppercase text-slate-400">Tokens (In / Out)</div>
                  <div className="mt-1 font-mono text-sm font-semibold text-white">
                    {totalIn} / {totalOut}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                  <div className="text-[11px] uppercase text-slate-400">Escalated</div>
                  <div className="mt-1 font-mono text-sm font-semibold text-white">
                    {String(Boolean(active.escalation?.escalated))} (
                    {active.escalation?.escalation_count ?? 0})
                  </div>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
                  <div className="text-[11px] uppercase text-slate-400">Cost</div>
                  <div className="mt-1 text-xs font-medium text-amber-300">
                    Unavailable (placeholder)
                  </div>
                </div>
              </div>

              <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
                <h4 className="mb-3 text-sm font-semibold text-white">
                  Recorded Pathway ({meta.run_tag})
                </h4>
                <PipelineFlowGraph plans={active.plans || []} />
              </div>

              <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
                <h4 className="text-sm font-semibold text-white">
                  Confidence & Escalation Details
                </h4>
                <div className="mt-3 space-y-2 text-xs">
                  {(active.confidence_reports || []).map((cr, idx) => (
                    <div
                      key={idx}
                      className="rounded-lg border border-slate-800 bg-slate-950/60 p-3"
                    >
                      <div className="flex justify-between font-medium text-slate-200">
                        <span>
                          Round {idx + 1}: {cr.decision}
                        </span>
                        <span className="font-mono">{Number(cr.score).toFixed(4)}</span>
                      </div>
                      <p className="mt-1 text-slate-400">{cr.reason}</p>
                    </div>
                  ))}
                  {active.escalation?.escalation_reasons?.length > 0 && (
                    <div className="rounded-lg border border-amber-500/30 bg-amber-950/20 p-3 text-amber-200">
                      <span className="font-semibold">Escalation reasons:</span>{" "}
                      {active.escalation.escalation_reasons.join("; ")}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
