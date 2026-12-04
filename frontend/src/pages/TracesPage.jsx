/**
 * Traces Page (/traces):
 * Inspects execution traces either LIVE from FastAPI SQLite (`GET /traces` and
 * `GET /traces/{query_id}?pipeline_name=...`) or from offline RECORDED dashboard
 * exports (`frontend/public/data/index.json` + `run_<tag>.json`).
 * Preserves and surfaces genuine backend/step errors honestly without hiding them.
 */
import { useCallback, useEffect, useState } from "react";
import { fetchDashboardRun, fetchTrace, fetchTraces } from "../api/client";
import { DetailSkeleton, TableSkeleton } from "../components/LoadingSkeleton";
import PipelineFlowGraph from "../components/PipelineFlowGraph";

const PIPELINE_OPTIONS = [
  { value: "", label: "All pipelines" },
  { value: "always_small", label: "always_small" },
  { value: "always_large", label: "always_large" },
  { value: "fixed_rag", label: "fixed_rag" },
  { value: "neuroroute_rules", label: "neuroroute_rules" },
];

const LIMIT_OPTIONS = [25, 50, 100, 250];

function formatDate(isoStr) {
  if (!isoStr) return "unavailable";
  const d = new Date(isoStr);
  if (Number.isNaN(d.getTime())) return String(isoStr);
  return `${d.toISOString().replace("T", " ").slice(0, 19)} UTC`;
}

function formatMs(ms) {
  if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "—";
  const val = Number(ms);
  return val >= 1000 ? `${(val / 1000).toFixed(2)} s` : `${val.toFixed(1)} ms`;
}

function formatConfidence(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  const num = Number(val);
  return `${num.toFixed(2)} (${Math.round(num * 100)}%)`;
}

function extractLiveEscalations(trace) {
  const plans = trace?.plans || [];
  const reports = trace?.confidence_reports || [];
  const attempts = [];

  for (let i = 0; i < plans.length; i += 1) {
    const plan = plans[i];
    if (plan.router_name === "escalation") {
      attempts.push({
        version: plan.version,
        router_name: plan.router_name,
        route_reason: plan.route_reason,
      });
    }
  }

  const reasons = [];
  for (const rep of reports) {
    if (rep.decision === "escalate" || rep.decision === "stop_low_confidence") {
      for (const r of rep.reasons || []) {
        reasons.push(`[${rep.decision}] ${r}`);
      }
    }
  }

  return { attempts, reasons };
}

function LiveTraceDetail({ trace, loading, error }) {
  if (loading) {
    return <DetailSkeleton />;
  }

  if (error) {
    return (
      <div
        role="alert"
        className="rounded-xl border border-rose-500/40 bg-rose-950/40 p-4 text-sm text-rose-200"
      >
        <div className="font-semibold">Failed to load trace details</div>
        <div className="mt-1 text-xs">{error}</div>
      </div>
    );
  }

  if (!trace) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-6 text-center text-sm text-slate-400">
        Select a row above to inspect the full execution trace.
      </div>
    );
  }

  const plans = trace.plans || [];
  const stepResults = trace.step_results || [];
  const resultByKey = new Map();
  for (const sr of stepResults) {
    resultByKey.set(`${sr.plan_id}::${sr.step_id}`, sr);
  }
  const stepErrors = stepResults.filter((s) => Boolean(s.error));
  const confReports = trace.confidence_reports || [];
  const { attempts: escalationAttempts, reasons: escalationReasons } =
    extractLiveEscalations(trace);

  return (
    <section
      aria-label="Live trace details"
      data-testid="live-trace-detail-panel"
      className="space-y-5 rounded-2xl border border-slate-800 bg-slate-900/70 p-5"
    >
      {/* Provenance & Metadata */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="rounded bg-emerald-500/20 px-2 py-0.5 text-xs font-bold uppercase tracking-wider text-emerald-300 ring-1 ring-emerald-500/40">
            LIVE TRACE
          </span>
          <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs text-sky-300">
            {trace.pipeline_name}
          </span>
          <span className="font-mono text-xs text-slate-400">
            query_id: {trace.query?.query_id}
          </span>
        </div>
        <span className="font-mono text-xs text-slate-400">
          {formatDate(trace.created_at || trace.query?.created_at)}
        </span>
      </div>

      {/* Query */}
      <div>
        <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
          Query
        </h3>
        <p className="mt-1 rounded-xl border border-slate-800 bg-slate-950/60 p-3 text-sm text-white">
          {trace.query?.text || "Unavailable"}
        </p>
        {trace.query?.image_ref && (
          <div className="mt-1 font-mono text-xs text-slate-400">
            image_ref: {trace.query.image_ref}
          </div>
        )}
      </div>

      {/* Estimator Features */}
      <div>
        <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
          Estimator Features
        </h3>
        {trace.features ? (
          <div className="mt-2 flex flex-wrap gap-2 text-xs">
            <span className="rounded-full border border-sky-500/40 bg-sky-950/40 px-3 py-1 font-medium text-sky-200">
              tier: {trace.features.predicted_tier}
            </span>
            <span className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1 text-slate-200">
              risk: {Number(trace.features.risk_score).toFixed(2)}
            </span>
            <span className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1 text-slate-200">
              difficulty: {Number(trace.features.difficulty_score).toFixed(2)}
            </span>
            <span className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1 text-slate-200">
              needs_retrieval: {String(trace.features.needs_retrieval)}
            </span>
            <span className="rounded-full border border-slate-700 bg-slate-950 px-3 py-1 text-slate-200">
              needs_tool: {String(trace.features.needs_tool)}
            </span>
          </div>
        ) : (
          <p className="mt-1 text-xs text-slate-400">
            Unavailable — static baseline pipelines do not invoke the complexity estimator.
          </p>
        )}
      </div>

      {/* Pathway Graph */}
      <div>
        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-400">
          Ordered Plans & Pathway Graph ({plans.length} plan{plans.length === 1 ? "" : "s"})
        </h3>
        <PipelineFlowGraph
          plans={plans}
          stepResults={stepResults}
          features={trace.features}
          routingOverheadMs={trace.routing_overhead_ms}
        />
      </div>

      {/* Ordered Plans & Steps Table */}
      <div className="space-y-3">
        {plans.map((plan, pIdx) => (
          <div
            key={plan.plan_id || pIdx}
            className="rounded-xl border border-slate-800 bg-slate-950/40 p-3"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono font-semibold text-white">
                  Plan v{plan.version ?? pIdx + 1}
                </span>
                <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-slate-300">
                  router: {plan.router_name}
                </span>
              </div>
              <span className="font-mono text-slate-400">
                {plan.route_reason || "no route_reason"}
              </span>
            </div>

            <div className="mt-2 overflow-x-auto">
              <table className="min-w-full text-left text-xs">
                <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                  <tr>
                    <th className="py-1.5 pr-3">Step</th>
                    <th className="py-1.5 pr-3">Type</th>
                    <th className="py-1.5 pr-3">Component</th>
                    <th className="py-1.5 pr-3">Latency</th>
                    <th className="py-1.5 pr-3">Tokens (In/Out)</th>
                    <th className="py-1.5">Error</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {(plan.steps || []).map((step) => {
                    const sr = resultByKey.get(`${plan.plan_id}::${step.step_id}`);
                    return (
                      <tr key={step.step_id}>
                        <td className="py-1.5 pr-3 font-mono text-slate-200">{step.step_id}</td>
                        <td className="py-1.5 pr-3 text-slate-300">{step.type}</td>
                        <td className="py-1.5 pr-3 font-mono text-slate-300">
                          {step.component}
                        </td>
                        <td className="py-1.5 pr-3 font-mono text-slate-300">
                          {formatMs(sr?.latency_ms)}
                        </td>
                        <td className="py-1.5 pr-3 font-mono text-slate-300">
                          {sr ? `${sr.input_tokens ?? 0} / ${sr.output_tokens ?? 0}` : "—"}
                        </td>
                        <td className="py-1.5 font-mono text-rose-300">
                          {sr?.error || <span className="text-slate-500">none</span>}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        ))}
      </div>

      {/* Confidence Reports & Escalation */}
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-950/40 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
            Confidence Reports ({confReports.length})
          </h3>
          {confReports.length === 0 ? (
            <p className="mt-2 text-xs text-slate-400">
              No confidence reports recorded (fixed baseline pipeline).
            </p>
          ) : (
            <div className="mt-2 space-y-2 text-xs">
              {confReports.map((cr, idx) => (
                <div
                  key={idx}
                  className="rounded-lg border border-slate-800 bg-slate-900/70 p-2.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono font-semibold text-white">
                      Decision: {cr.decision}
                    </span>
                    <span className="font-mono text-sky-300">
                      score={Number(cr.score).toFixed(2)}
                    </span>
                  </div>
                  {Array.isArray(cr.reasons) && cr.reasons.length > 0 && (
                    <ul className="mt-1 list-disc pl-4 text-slate-300">
                      {cr.reasons.map((r, rIdx) => (
                        <li key={rIdx}>{r}</li>
                      ))}
                    </ul>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-950/40 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
            Escalation Attempts & Reasons
          </h3>
          {escalationAttempts.length === 0 && escalationReasons.length === 0 ? (
            <p className="mt-2 text-xs text-slate-400">No escalation triggered.</p>
          ) : (
            <div className="mt-2 space-y-2 text-xs">
              <div className="font-mono text-amber-300">
                Escalation attempts: {escalationAttempts.length}
              </div>
              {escalationAttempts.map((att, idx) => (
                <div
                  key={idx}
                  className="rounded border border-amber-500/30 bg-amber-950/20 px-2.5 py-1.5 font-mono text-amber-200"
                >
                  Plan v{att.version} ({att.router_name}): {att.route_reason}
                </div>
              ))}
              {escalationReasons.length > 0 && (
                <ul className="list-disc pl-4 text-slate-300">
                  {escalationReasons.map((reason, idx) => (
                    <li key={idx}>{reason}</li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Explicit Step Errors + Final Answer & Final Confidence */}
      {stepErrors.length > 0 && (
        <div
          role="alert"
          className="rounded-xl border border-rose-500/40 bg-rose-950/40 p-3 text-xs text-rose-200"
        >
          <div className="font-semibold">Recorded Step Errors:</div>
          <ul className="mt-1 list-disc pl-5 font-mono">
            {stepErrors.map((se) => (
              <li key={`${se.plan_id}-${se.step_id}`}>
                {se.step_id}: {se.error}
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 lg:col-span-2">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
            Final Answer
          </h3>
          <div className="mt-2 whitespace-pre-wrap text-sm text-white">
            {trace.final_answer?.trim() ? (
              trace.final_answer
            ) : (
              <span className="italic text-slate-400">No final answer recorded.</span>
            )}
          </div>
        </div>

        <div className="space-y-2 rounded-xl border border-slate-800 bg-slate-950/60 p-4 text-xs">
          <div>
            <div className="uppercase text-slate-400">Final Confidence</div>
            <div className="mt-0.5 font-mono text-base font-semibold text-white">
              {trace.final_confidence !== null && trace.final_confidence !== undefined
                ? formatConfidence(trace.final_confidence)
                : "Unavailable"}
            </div>
          </div>
          <div>
            <div className="uppercase text-slate-400">Total Latency / Overhead</div>
            <div className="mt-0.5 font-mono text-slate-200">
              {formatMs(trace.total_latency_ms)} / {formatMs(trace.routing_overhead_ms)}
            </div>
          </div>
          <div>
            <div className="uppercase text-slate-400">Cost</div>
            <div className="mt-0.5 text-amber-300">Unavailable (placeholder)</div>
          </div>
        </div>
      </div>
    </section>
  );
}

function RecordedTraceDetail({ example, meta }) {
  if (!example) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-6 text-center text-sm text-slate-400">
        Select a recorded example above to inspect its exported plan, steps, and confidence reports.
      </div>
    );
  }

  const plans = example.plans || [];
  const confReports = example.confidence_reports || [];
  const escalation = example.escalation || {};

  return (
    <section
      aria-label="Recorded example details"
      data-testid="recorded-trace-detail-panel"
      className="space-y-5 rounded-2xl border border-slate-800 bg-slate-900/70 p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="rounded bg-amber-500 px-2 py-0.5 font-bold uppercase tracking-wider text-slate-950">
            RECORDED
          </span>
          <span className="font-mono text-sky-300">{example.item_id}</span>
          <span className="rounded bg-slate-800 px-2 py-0.5 text-slate-300">
            run: {meta?.run_tag || "unknown"}
          </span>
          <span className="rounded bg-slate-800 px-2 py-0.5 text-slate-300">
            {example.category} / {example.subtype}
          </span>
          <span
            className={`rounded px-2 py-0.5 font-medium ${
              example.correct
                ? "bg-emerald-500/20 text-emerald-300"
                : "bg-rose-500/20 text-rose-300"
            }`}
          >
            {example.correct ? "correct" : "incorrect"}
          </span>
        </div>
        <span className="font-mono text-xs text-slate-400">{formatDate(meta?.date)}</span>
      </div>

      <div>
        <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
          Query
        </h3>
        <p className="mt-1 rounded-xl border border-slate-800 bg-slate-950/60 p-3 text-sm text-white">
          {example.question}
        </p>
      </div>

      <div>
        <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
          Estimator Features
        </h3>
        <p className="mt-1 text-xs text-slate-400">
          Unavailable in compact dashboard export (live SQLite traces via{" "}
          <span className="font-mono">GET /traces/{"{id}"}</span> retain full feature vectors). Route
          reason: <span className="font-mono text-slate-200">{example.route_reason || "—"}</span>
        </p>
      </div>

      <div>
        <h3 className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-400">
          Ordered Plans & Steps ({plans.length})
        </h3>
        <PipelineFlowGraph plans={plans} />
        <div className="mt-3 space-y-3">
          {plans.map((plan, pIdx) => (
            <div
              key={pIdx}
              className="rounded-xl border border-slate-800 bg-slate-950/40 p-3"
            >
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-mono font-semibold text-white">
                  Plan v{plan.version ?? pIdx + 1} ({plan.router_name})
                </span>
                <span className="font-mono text-slate-400">{plan.route_reason}</span>
              </div>
              <div className="mt-2 overflow-x-auto">
                <table className="min-w-full text-left text-xs">
                  <thead className="border-b border-slate-800 text-[11px] uppercase text-slate-400">
                    <tr>
                      <th className="py-1.5 pr-3">Step</th>
                      <th className="py-1.5 pr-3">Type</th>
                      <th className="py-1.5 pr-3">Component</th>
                      <th className="py-1.5 pr-3">Latency</th>
                      <th className="py-1.5 pr-3">Tokens (In/Out)</th>
                      <th className="py-1.5">Error</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {(plan.steps || []).map((step) => (
                      <tr key={step.step_id}>
                        <td className="py-1.5 pr-3 font-mono text-slate-200">{step.step_id}</td>
                        <td className="py-1.5 pr-3 text-slate-300">{step.type}</td>
                        <td className="py-1.5 pr-3 font-mono text-slate-300">{step.component}</td>
                        <td className="py-1.5 pr-3 font-mono text-slate-300">
                          {formatMs(step.latency_ms)}
                        </td>
                        <td className="py-1.5 pr-3 font-mono text-slate-300">
                          {step.input_tokens ?? 0} / {step.output_tokens ?? 0}
                        </td>
                        <td className="py-1.5 font-mono text-rose-300">
                          {step.error || <span className="text-slate-500">none</span>}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-950/40 p-4">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
            Confidence Reports ({confReports.length})
          </h3>
          <div className="mt-2 space-y-2 text-xs">
            {confReports.map((cr, idx) => (
              <div key={idx} className="rounded-lg border border-slate-800 bg-slate-900/70 p-2.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono font-semibold text-white">
                    Decision: {cr.decision}
                  </span>
                  <span className="font-mono text-sky-300">
                    score={Number(cr.score).toFixed(2)}
                  </span>
                </div>
                {Array.isArray(cr.reasons) && cr.reasons.length > 0 && (
                  <ul className="mt-1 list-disc pl-4 text-slate-300">
                    {cr.reasons.map((r, rIdx) => (
                      <li key={rIdx}>{r}</li>
                    ))}
                  </ul>
                )}
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-950/40 p-4 text-xs">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
            Escalation Summary
          </h3>
          <div className="mt-2 space-y-1 text-slate-300">
            <div>
              Escalated:{" "}
              <span className="font-mono text-white">
                {String(Boolean(escalation.escalated))} ({escalation.escalation_count ?? 0})
              </span>
            </div>
            <div>
              Context-free fallback:{" "}
              <span className="font-mono text-white">
                {String(Boolean(escalation.used_context_free_fallback))}
              </span>
            </div>
            {Array.isArray(escalation.escalation_reasons) &&
            escalation.escalation_reasons.length > 0 ? (
              <ul className="mt-1 list-disc pl-4 text-amber-200">
                {escalation.escalation_reasons.map((r, idx) => (
                  <li key={idx}>{r}</li>
                ))}
              </ul>
            ) : (
              <div className="text-slate-400">No escalation reasons recorded.</div>
            )}
          </div>
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 lg:col-span-2">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-400">
            Recorded Answer Excerpt
          </h3>
          <div className="mt-2 whitespace-pre-wrap text-sm text-white">
            {example.answer_excerpt || "Unavailable"}
          </div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 text-xs">
          <div className="uppercase text-slate-400">Final Confidence</div>
          <div className="mt-1 text-slate-400">
            Unavailable in compact export (see individual confidence reports above).
          </div>
        </div>
      </div>
    </section>
  );
}

export default function TracesPage({ latestRunState }) {
  const [sourceMode, setSourceMode] = useState("live");

  // Live trace list state
  const [pipelineFilter, setPipelineFilter] = useState("");
  const [limit, setLimit] = useState(100);
  const [liveRows, setLiveRows] = useState([]);
  const [listLoading, setListLoading] = useState(false);
  const [listError, setListError] = useState(null);
  const [refreshTick, setRefreshTick] = useState(0);

  // Selected live trace detail state
  const [selectedLiveKey, setSelectedLiveKey] = useState(null);
  const [selectedLiveTrace, setSelectedLiveTrace] = useState(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState(null);

  // Recorded mode selection state
  const [selectedRunTag, setSelectedRunTag] = useState("");
  const [customRunData, setCustomRunData] = useState(null);
  const [customRunLoading, setCustomRunLoading] = useState(false);
  const [customRunError, setCustomRunError] = useState(null);
  const [selectedRecordedId, setSelectedRecordedId] = useState(null);

  const loadLiveList = useCallback((signal) => {
    setListLoading(true);
    setListError(null);
    return fetchTraces({ pipelineName: pipelineFilter, limit }, signal)
      .then((rows) => {
        if (!Array.isArray(rows)) {
          throw new Error("Malformed /traces response: expected a JSON array.");
        }
        setLiveRows(rows);
      })
      .catch((err) => {
        if (err?.name === "AbortError") return;
        setLiveRows([]);
        setListError(err?.message || "Unable to fetch live traces from backend.");
      })
      .finally(() => {
        if (!signal?.aborted) {
          setListLoading(false);
        }
      });
  }, [pipelineFilter, limit]);

  useEffect(() => {
    if (sourceMode !== "live") return undefined;
    const controller = new AbortController();
    loadLiveList(controller.signal);
    return () => controller.abort();
  }, [sourceMode, loadLiveList, refreshTick]);

  // Fetch individual trace detail when a row is clicked.
  const handleSelectLiveRow = (row) => {
    const key = `${row.query_id}::${row.pipeline_name}`;
    setSelectedLiveKey(key);
    setDetailLoading(true);
    setDetailError(null);
    fetchTrace(row.query_id, row.pipeline_name)
      .then((trace) => {
        if (!trace || !trace.query) {
          throw new Error("Malformed trace payload returned from backend.");
        }
        setSelectedLiveTrace(trace);
      })
      .catch((err) => {
        setSelectedLiveTrace(null);
        setDetailError(err?.message || "Failed to load trace detail.");
      })
      .finally(() => {
        setDetailLoading(false);
      });
  };

  // Switch between multiple exported runs if index.json lists more than one.
  const runsIndex = latestRunState?.index?.runs || [];
  const defaultRunTag = latestRunState?.latestRun?.meta?.run_tag || "";
  const effectiveRunTag = selectedRunTag || defaultRunTag;

  useEffect(() => {
    if (
      !effectiveRunTag ||
      effectiveRunTag === defaultRunTag ||
      sourceMode !== "recorded"
    ) {
      setCustomRunData(null);
      setCustomRunError(null);
      return undefined;
    }
    const entry = runsIndex.find((r) => r.run_tag === effectiveRunTag);
    if (!entry) return undefined;

    const controller = new AbortController();
    setCustomRunLoading(true);
    setCustomRunError(null);
    fetchDashboardRun(entry.file, controller.signal)
      .then((data) => setCustomRunData(data))
      .catch((err) => {
        if (err?.name === "AbortError") return;
        setCustomRunError(err?.message || "Unable to load selected recorded run.");
      })
      .finally(() => {
        if (!controller.signal.aborted) setCustomRunLoading(false);
      });
    return () => controller.abort();
  }, [effectiveRunTag, defaultRunTag, runsIndex, sourceMode]);

  const activeRun =
    effectiveRunTag === defaultRunTag ? latestRunState?.latestRun : customRunData;
  const recordedExamples = Array.isArray(activeRun?.examples) ? activeRun.examples : [];
  const activeRecordedExample =
    recordedExamples.find((ex) => ex.item_id === selectedRecordedId) ||
    recordedExamples[0] ||
    null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">Trace Explorer</h1>
          <p className="mt-1 text-sm text-slate-400">
            Inspect per-query estimator features, ordered execution plans, step errors, confidence
            decisions, and escalation trails.
          </p>
        </div>

        <div
          role="group"
          aria-label="Trace data source"
          className="inline-flex rounded-xl border border-slate-800 bg-slate-900 p-1 text-xs font-medium"
        >
          <button
            type="button"
            onClick={() => setSourceMode("live")}
            data-testid="traces-mode-live"
            className={`rounded-lg px-3 py-1.5 transition ${
              sourceMode === "live"
                ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40"
                : "text-slate-300 hover:text-white"
            }`}
          >
            Live (SQLite)
          </button>
          <button
            type="button"
            onClick={() => setSourceMode("recorded")}
            data-testid="traces-mode-recorded"
            className={`rounded-lg px-3 py-1.5 transition ${
              sourceMode === "recorded"
                ? "bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/40"
                : "text-slate-300 hover:text-white"
            }`}
          >
            Recorded Examples
          </button>
        </div>
      </div>

      {sourceMode === "live" ? (
        <div className="space-y-5">
          {/* Live Provenance & Filters */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4 text-xs">
            <div className="flex flex-wrap items-center gap-3">
              <span className="rounded bg-emerald-500/20 px-2 py-0.5 font-bold uppercase tracking-wider text-emerald-300 ring-1 ring-emerald-500/40">
                LIVE
              </span>

              <label className="flex items-center gap-2 text-slate-300">
                <span>Pipeline</span>
                <select
                  value={pipelineFilter}
                  onChange={(e) => setPipelineFilter(e.target.value)}
                  data-testid="traces-pipeline-filter"
                  className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
                >
                  {PIPELINE_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="flex items-center gap-2 text-slate-300">
                <span>Limit</span>
                <select
                  value={limit}
                  onChange={(e) => setLimit(Number(e.target.value))}
                  data-testid="traces-limit-filter"
                  className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-slate-100"
                >
                  {LIMIT_OPTIONS.map((val) => (
                    <option key={val} value={val}>
                      {val}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <button
              type="button"
              onClick={() => setRefreshTick((t) => t + 1)}
              className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
            >
              Refresh
            </button>
          </div>

          {/* Live List */}
          {listLoading ? (
            <TableSkeleton rows={5} columns={6} />
          ) : listError ? (
            <div
              role="alert"
              className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-500/40 bg-rose-950/40 p-4 text-sm text-rose-200"
            >
              <div>
                <div className="font-semibold">Unable to load live traces</div>
                <div className="mt-1 text-xs">{listError}</div>
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={() => setRefreshTick((t) => t + 1)}
                  className="rounded-lg border border-rose-400/40 bg-rose-900/40 px-3 py-1.5 text-xs font-medium text-rose-100 hover:bg-rose-900/60"
                >
                  Retry
                </button>
                <button
                  type="button"
                  onClick={() => setSourceMode("recorded")}
                  className="rounded-lg bg-amber-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-amber-400"
                >
                  View Recorded Examples
                </button>
              </div>
            </div>
          ) : liveRows.length === 0 ? (
            <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-6 text-center text-sm text-slate-400">
              No live traces found for this filter. Run a query on Playground or Compare first, or
              switch to Recorded Examples.
            </div>
          ) : (
            <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/70">
              <table className="min-w-full text-left text-xs" data-testid="live-traces-table">
                <thead className="border-b border-slate-800 bg-slate-950/60 text-[11px] uppercase text-slate-400">
                  <tr>
                    <th className="px-4 py-3">Query</th>
                    <th className="px-4 py-3">Pipeline</th>
                    <th className="px-4 py-3">Tier</th>
                    <th className="px-4 py-3">Confidence</th>
                    <th className="px-4 py-3">Latency</th>
                    <th className="px-4 py-3">Timestamp</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70">
                  {liveRows.map((row) => {
                    const rowKey = `${row.query_id}::${row.pipeline_name}`;
                    const isSelected = selectedLiveKey === rowKey;
                    return (
                      <tr
                        key={rowKey}
                        onClick={() => handleSelectLiveRow(row)}
                        className={`cursor-pointer transition ${
                          isSelected
                            ? "bg-sky-500/15 text-white"
                            : "text-slate-300 hover:bg-slate-800/60"
                        }`}
                      >
                        <td className="max-w-xs px-4 py-2.5">
                          <div className="truncate font-medium text-white" title={row.query_text}>
                            {row.query_text}
                          </div>
                          <div className="font-mono text-[10px] text-slate-400">
                            {row.query_id}
                          </div>
                        </td>
                        <td className="px-4 py-2.5 font-mono text-sky-300">
                          {row.pipeline_name}
                        </td>
                        <td className="px-4 py-2.5 font-mono">
                          {row.predicted_tier || <span className="text-slate-500">—</span>}
                        </td>
                        <td className="px-4 py-2.5 font-mono">
                          {formatConfidence(row.final_confidence)}
                        </td>
                        <td className="px-4 py-2.5 font-mono">
                          {formatMs(row.total_latency_ms)}
                        </td>
                        <td className="whitespace-nowrap px-4 py-2.5 font-mono text-slate-400">
                          {formatDate(row.created_at)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {/* Selected Live Trace Detail */}
          <LiveTraceDetail
            trace={selectedLiveTrace}
            loading={detailLoading}
            error={detailError}
          />
        </div>
      ) : (
        <div className="space-y-5">
          {/* Recorded Provenance Header */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/40 bg-amber-950/30 px-4 py-3 text-xs text-amber-100">
            <div className="flex flex-wrap items-center gap-2">
              <span className="rounded bg-amber-500 px-2 py-0.5 font-bold uppercase tracking-wider text-slate-950">
                RECORDED
              </span>
              <span>
                Exported examples from run{" "}
                <strong className="font-mono text-white">
                  {activeRun?.meta?.run_tag || "unknown"}
                </strong>
              </span>
              {activeRun?.meta && (
                <span className="text-amber-300/90">
                  ({activeRun.meta.split} split • mode: {activeRun.meta.execution_mode})
                </span>
              )}
            </div>

            {runsIndex.length > 1 ? (
              <label className="flex items-center gap-2">
                <span>Run</span>
                <select
                  value={effectiveRunTag}
                  onChange={(e) => {
                    setSelectedRunTag(e.target.value);
                    setSelectedRecordedId(null);
                  }}
                  className="rounded border border-amber-500/40 bg-slate-950 px-2 py-1 text-xs text-white"
                >
                  {runsIndex.map((r) => (
                    <option key={r.run_tag} value={r.run_tag}>
                      {r.run_tag} ({r.split})
                    </option>
                  ))}
                </select>
              </label>
            ) : (
              <span className="font-mono text-amber-200/90">
                Date: {formatDate(activeRun?.meta?.date)}
              </span>
            )}
          </div>

          {latestRunState?.loading || customRunLoading ? (
            <TableSkeleton rows={5} columns={5} />
          ) : latestRunState?.error || customRunError ? (
            <div
              role="alert"
              className="rounded-xl border border-rose-500/40 bg-rose-950/40 p-4 text-sm text-rose-200"
            >
              {latestRunState?.error || customRunError}
            </div>
          ) : recordedExamples.length === 0 ? (
            <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-6 text-center text-sm text-slate-400">
              No recorded examples available in this exported run.
            </div>
          ) : (
            <>
              <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/70">
                <table className="min-w-full text-left text-xs" data-testid="recorded-traces-table">
                  <thead className="border-b border-slate-800 bg-slate-950/60 text-[11px] uppercase text-slate-400">
                    <tr>
                      <th className="px-4 py-3">Item ID</th>
                      <th className="px-4 py-3">Question</th>
                      <th className="px-4 py-3">Category</th>
                      <th className="px-4 py-3">Outcome</th>
                      <th className="px-4 py-3">Slot</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {recordedExamples.map((ex) => {
                      const isSelected = activeRecordedExample?.item_id === ex.item_id;
                      return (
                        <tr
                          key={ex.item_id}
                          onClick={() => setSelectedRecordedId(ex.item_id)}
                          className={`cursor-pointer transition ${
                            isSelected
                              ? "bg-sky-500/15 text-white"
                              : "text-slate-300 hover:bg-slate-800/60"
                          }`}
                        >
                          <td className="px-4 py-2.5 font-mono text-sky-300">{ex.item_id}</td>
                          <td className="max-w-sm px-4 py-2.5">
                            <div className="truncate font-medium text-white" title={ex.question}>
                              {ex.question}
                            </div>
                          </td>
                          <td className="px-4 py-2.5">{ex.category}</td>
                          <td className="px-4 py-2.5">
                            <span
                              className={`rounded px-2 py-0.5 text-[10px] font-medium ${
                                ex.correct
                                  ? "bg-emerald-500/20 text-emerald-300"
                                  : "bg-rose-500/20 text-rose-300"
                              }`}
                            >
                              {ex.correct ? "correct" : "incorrect"}
                            </span>
                          </td>
                          <td className="px-4 py-2.5 font-mono text-slate-400">
                            {ex.selection_slot}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <RecordedTraceDetail
                example={activeRecordedExample}
                meta={activeRun?.meta}
              />
            </>
          )}
        </div>
      )}
    </div>
  );
}
