/**
 * Renders full live Trace details for the Playground page:
 * - Answer card & explicit step/LLM errors
 * - Estimator Feature badges
 * - Route reason & probe similarity
 * - Pipeline pathway flow graph (PipelineFlowGraph)
 * - Confidence gauge, decision, signals, and reasons
 * - Retrieved passages accordion
 * - Metrics row (latency, routing overhead, tokens, honest cost status)
 */
import { useState } from "react";
import PipelineFlowGraph from "./PipelineFlowGraph";

function extractPassagesFromTrace(trace, queryResponse) {
  if (!trace) return [];
  const stepTypeByKey = new Map();
  for (const plan of trace.plans || []) {
    for (const step of plan.steps || []) {
      stepTypeByKey.set(`${plan.plan_id}::${step.step_id}`, {
        type: step.type,
        routerName: plan.router_name,
      });
    }
  }

  // Prefer retrieved passages from executed non-probe retrieve steps (has full passage text).
  const passages = [];
  for (const sr of trace.step_results || []) {
    const meta = stepTypeByKey.get(`${sr.plan_id}::${sr.step_id}`);
    if (
      meta &&
      meta.type === "retrieve" &&
      meta.routerName !== "rules_probe" &&
      !sr.error &&
      sr.output
    ) {
      try {
        const parsed = JSON.parse(sr.output);
        if (Array.isArray(parsed)) {
          passages.push(...parsed);
        }
      } catch {
        // Ignore malformed passage JSON.
      }
    }
  }

  if (passages.length > 0) {
    return passages;
  }

  // Fallback to compact QueryResponse.retrieved metadata if StepResult output had none.
  return (queryResponse?.retrieved || []).map((item) => ({
    ...item,
    text: null,
  }));
}

function formatMs(ms) {
  if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "unavailable";
  return `${Number(ms).toFixed(1)} ms`;
}

export default function TraceDetails({ trace, queryResponse }) {
  const [openPassageIdx, setOpenPassageIdx] = useState(0);

  if (!trace) return null;

  const features = trace.features;
  const plans = trace.plans || [];
  const stepResults = trace.step_results || [];
  const confReports = trace.confidence_reports || [];
  const latestConf = confReports[confReports.length - 1] || null;
  const finalPlan = plans[plans.length - 1] || null;
  const routeReason =
    finalPlan?.route_reason || queryResponse?.route_reason || "Fixed static baseline";

  const totalInputTokens = stepResults.reduce((acc, s) => acc + (s.input_tokens || 0), 0);
  const totalOutputTokens = stepResults.reduce((acc, s) => acc + (s.output_tokens || 0), 0);
  const stepErrors = stepResults.filter((s) => Boolean(s.error));
  const passages = extractPassagesFromTrace(trace, queryResponse);

  const confValue =
    trace.final_confidence !== null && trace.final_confidence !== undefined
      ? Number(trace.final_confidence)
      : latestConf?.score !== undefined
      ? Number(latestConf.score)
      : null;
  const confPct = confValue !== null ? Math.round(confValue * 100) : null;

  const decisionBadgeStyle = {
    return: "bg-emerald-500/20 text-emerald-300 border-emerald-500/40",
    escalate: "bg-amber-500/20 text-amber-300 border-amber-500/40",
    stop_low_confidence: "bg-rose-500/20 text-rose-300 border-rose-500/40",
  }[latestConf?.decision] || "bg-slate-800 text-slate-300 border-slate-700";

  const tierStyle = {
    easy: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
    moderate: "bg-sky-500/15 text-sky-300 border-sky-500/30",
    high_risk: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  }[features?.predicted_tier] || "bg-slate-800 text-slate-300 border-slate-700";

  return (
    <div className="space-y-6" data-testid="live-trace-details">
      {/* Answer & Route Reason */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-xs font-semibold uppercase tracking-wide text-emerald-300 ring-1 ring-emerald-500/40">
              Live Response
            </span>
            <span className="font-mono text-xs text-slate-400">
              pipeline: <strong className="text-slate-200">{trace.pipeline_name}</strong>
            </span>
          </div>
          <span className="font-mono text-xs text-slate-500">
            query_id: {trace.query?.query_id}
          </span>
        </div>

        {(queryResponse?.error || stepErrors.length > 0) && (
          <div className="mt-4 rounded-xl border border-rose-500/40 bg-rose-950/50 p-3 text-sm text-rose-200">
            <div className="font-semibold">Execution / LLM Error Reported:</div>
            <ul className="mt-1 list-disc pl-5 text-xs">
              {queryResponse?.error && <li>{queryResponse.error}</li>}
              {stepErrors.map((se) => (
                <li key={`${se.plan_id}-${se.step_id}`}>
                  {se.step_id}: {se.error}
                </li>
              ))}
            </ul>
          </div>
        )}

        <div className="mt-4 whitespace-pre-wrap rounded-xl border border-slate-800 bg-slate-950/70 p-4 text-sm leading-relaxed text-slate-100">
          {trace.final_answer?.trim() ? (
            trace.final_answer
          ) : (
            <span className="italic text-slate-500">No answer text produced.</span>
          )}
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-slate-400">
          <span className="font-semibold text-slate-300">Route reason:</span>
          <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-slate-200">
            {routeReason}
          </span>
          {queryResponse?.probe_score !== null && queryResponse?.probe_score !== undefined && (
            <span className="rounded bg-indigo-950/70 px-2 py-0.5 font-mono text-indigo-300 ring-1 ring-indigo-500/30">
              probe_score={Number(queryResponse.probe_score).toFixed(4)}
            </span>
          )}
        </div>
      </section>

      {/* Metrics Row */}
      <section className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
          <div className="text-[11px] uppercase tracking-wide text-slate-400">Total Latency</div>
          <div className="mt-1 font-mono text-base font-semibold text-white">
            {formatMs(trace.total_latency_ms)}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
          <div className="text-[11px] uppercase tracking-wide text-slate-400">Routing Overhead</div>
          <div className="mt-1 font-mono text-base font-semibold text-white">
            {formatMs(trace.routing_overhead_ms)}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
          <div className="text-[11px] uppercase tracking-wide text-slate-400">Input Tokens</div>
          <div className="mt-1 font-mono text-base font-semibold text-white">
            {totalInputTokens}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
          <div className="text-[11px] uppercase tracking-wide text-slate-400">Output Tokens</div>
          <div className="mt-1 font-mono text-base font-semibold text-white">
            {totalOutputTokens}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
          <div className="text-[11px] uppercase tracking-wide text-slate-400">Plan Versions</div>
          <div className="mt-1 font-mono text-base font-semibold text-white">
            {plans.length}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3">
          <div className="text-[11px] uppercase tracking-wide text-slate-400">Cost</div>
          <div className="mt-1 text-xs font-medium text-amber-300">
            {Number(trace.total_cost) > 0
              ? `$${Number(trace.total_cost).toFixed(6)} (notional)`
              : "Unavailable (placeholder)"}
          </div>
        </div>
      </section>

      {/* Estimator Features */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        <h3 className="text-sm font-semibold text-white">Estimator Features</h3>
        {features ? (
          <div className="mt-3 flex flex-wrap gap-2 text-xs">
            <span className={`rounded-full border px-3 py-1 font-medium ${tierStyle}`}>
              tier: {features.predicted_tier}
            </span>
            <span className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1 text-slate-200">
              risk: {Number(features.risk_score).toFixed(2)}
            </span>
            <span className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1 text-slate-200">
              difficulty: {Number(features.difficulty_score).toFixed(2)}
            </span>
            <span
              className={`rounded-full border px-3 py-1 ${
                features.needs_retrieval
                  ? "border-indigo-500/40 bg-indigo-950/60 text-indigo-200"
                  : "border-slate-700 bg-slate-950 text-slate-400"
              }`}
            >
              needs_retrieval: {String(features.needs_retrieval)}
            </span>
            <span
              className={`rounded-full border px-3 py-1 ${
                features.needs_tool
                  ? "border-amber-500/40 bg-amber-950/60 text-amber-200"
                  : "border-slate-700 bg-slate-950 text-slate-400"
              }`}
            >
              needs_tool: {String(features.needs_tool)}
            </span>
          </div>
        ) : (
          <p className="mt-2 text-xs text-slate-400">
            Unavailable — static baseline pipelines do not invoke the complexity estimator.
          </p>
        )}
      </section>

      {/* Pipeline Pathway Flow Graph */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
        <h3 className="mb-3 text-sm font-semibold text-white">Pipeline Pathway</h3>
        <PipelineFlowGraph
          plans={plans}
          stepResults={stepResults}
          features={features}
          routingOverheadMs={trace.routing_overhead_ms}
          probeScore={queryResponse?.probe_score}
        />
      </section>

      {/* Confidence Gauge & Retrieved Passages */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-white">Confidence & Decision</h3>
            {latestConf && (
              <span className={`rounded-full border px-2.5 py-0.5 text-xs font-medium ${decisionBadgeStyle}`}>
                {latestConf.decision}
              </span>
            )}
          </div>

          <div className="mt-4">
            <div className="flex items-baseline justify-between text-xs">
              <span className="text-slate-400">Final Confidence</span>
              <span className="font-mono text-lg font-bold text-white">
                {confValue !== null ? `${confValue.toFixed(2)} (${confPct}%)` : "unavailable"}
              </span>
            </div>
            <div className="mt-2 h-3 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className={`h-full transition-all ${
                  confValue === null
                    ? "bg-slate-600"
                    : confValue >= 0.75
                    ? "bg-emerald-500"
                    : confValue >= 0.55
                    ? "bg-sky-500"
                    : "bg-amber-500"
                }`}
                style={{ width: `${confPct ?? 0}%` }}
              />
            </div>
          </div>

          {confReports.length > 0 ? (
            <div className="mt-4 space-y-2">
              {confReports.map((cr, idx) => (
                <div
                  key={idx}
                  className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs"
                >
                  <div className="flex items-center justify-between text-slate-300">
                    <span className="font-semibold">
                      Round {idx + 1} ({cr.decision})
                    </span>
                    <span className="font-mono">{Number(cr.score).toFixed(4)}</span>
                  </div>
                  <p className="mt-1 text-slate-400">{cr.reason}</p>
                </div>
              ))}
            </div>
          ) : (
            <p className="mt-3 text-xs text-slate-400">No confidence reports recorded.</p>
          )}
        </section>

        <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
          <h3 className="text-sm font-semibold text-white">
            Retrieved Passages ({passages.length})
          </h3>
          {passages.length === 0 ? (
            <p className="mt-3 text-xs text-slate-400">
              No retrieval passages used for the final answer.
            </p>
          ) : (
            <div className="mt-3 space-y-2">
              {passages.map((p, idx) => {
                const isOpen = openPassageIdx === idx;
                return (
                  <div
                    key={`${p.passage_id}-${idx}`}
                    className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950/60"
                  >
                    <button
                      type="button"
                      onClick={() => setOpenPassageIdx(isOpen ? -1 : idx)}
                      className="flex w-full items-center justify-between gap-3 px-3 py-2.5 text-left text-xs hover:bg-slate-900"
                    >
                      <span className="font-medium text-slate-200">
                        [{idx + 1}] {p.title || p.passage_id}
                      </span>
                      <span className="flex items-center gap-2 font-mono text-indigo-300">
                        <span>sim={Number(p.score).toFixed(4)}</span>
                        <span className="text-slate-500">{isOpen ? "−" : "+"}</span>
                      </span>
                    </button>
                    {isOpen && (
                      <div className="border-t border-slate-800 px-3 py-2.5 text-xs leading-relaxed text-slate-300">
                        {p.text ? (
                          p.text
                        ) : (
                          <span className="italic text-slate-500">
                            Passage text unavailable in compact summary.
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
