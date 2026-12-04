/**
 * Dashboard Page (Task 21):
 * Loads exported static run records via frontend/public/data/index.json and
 * renders run metadata, headline metrics table, 6 Recharts visualizations with
 * sample sizes (n), and a dynamic "How to read this" caveats section.
 */
import { useEffect, useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ErrorBar,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fetchDashboardIndex, fetchDashboardRun } from "../api/client";

const PIPELINE_COLORS = {
  always_small: "#94a3b8",
  always_large: "#a78bfa",
  fixed_rag: "#f59e0b",
  neuroroute_rules: "#38bdf8",
};

function formatDate(isoStr) {
  if (!isoStr) return "unavailable";
  const d = new Date(isoStr);
  return Number.isNaN(d.getTime())
    ? String(isoStr)
    : d.toISOString().replace("T", " ").slice(0, 19) + " UTC";
}

function fmtNum(val, decimals = 1, fallback = "unavailable") {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return fallback;
  return Number(val).toFixed(decimals);
}

function ChartCard({ title, sampleNote, children }) {
  return (
    <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-sm font-semibold text-white">{title}</h3>
        <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300">
          {sampleNote}
        </span>
      </div>
      <div className="h-64 w-full">{children}</div>
    </section>
  );
}

export default function DashboardPage() {
  const [runs, setRuns] = useState([]);
  const [selectedFile, setSelectedFile] = useState("");
  const [indexLoading, setIndexLoading] = useState(true);
  const [indexError, setIndexError] = useState(null);

  const [runData, setRunData] = useState(null);
  const [runLoading, setRunLoading] = useState(false);
  const [runError, setRunError] = useState(null);

  // Load run index once from /data/index.json.
  useEffect(() => {
    const controller = new AbortController();
    async function loadIndex() {
      setIndexLoading(true);
      setIndexError(null);
      try {
        const idx = await fetchDashboardIndex(controller.signal);
        if (!idx || !Array.isArray(idx.runs)) {
          throw new Error("Malformed index.json: expected a 'runs' array.");
        }
        const sorted = [...idx.runs].sort((a, b) =>
          String(b.date || "").localeCompare(String(a.date || ""))
        );
        setRuns(sorted);
        if (sorted.length > 0 && sorted[0].file) {
          setSelectedFile(sorted[0].file);
        }
      } catch (err) {
        if (err?.name === "AbortError") return;
        setIndexError(err?.message || "Failed to load run index.");
      } finally {
        setIndexLoading(false);
      }
    }
    loadIndex();
    return () => controller.abort();
  }, []);

  // Load selected run_<tag>.json whenever selection changes.
  useEffect(() => {
    if (!selectedFile) {
      setRunData(null);
      return undefined;
    }
    const controller = new AbortController();
    async function loadRun() {
      setRunLoading(true);
      setRunError(null);
      try {
        const payload = await fetchDashboardRun(selectedFile, controller.signal);
        if (
          !payload ||
          typeof payload !== "object" ||
          !payload.meta ||
          !payload.pipelines ||
          typeof payload.pipelines !== "object"
        ) {
          throw new Error(
            `Malformed exported run JSON (${selectedFile}): missing meta or pipelines.`
          );
        }
        setRunData(payload);
      } catch (err) {
        if (err?.name === "AbortError") return;
        setRunData(null);
        setRunError(err?.message || `Failed to load ${selectedFile}.`);
      } finally {
        setRunLoading(false);
      }
    }
    loadRun();
    return () => controller.abort();
  }, [selectedFile]);

  const pipelineNames = useMemo(() => {
    if (!runData?.pipelines) return [];
    return Object.keys(runData.pipelines);
  }, [runData]);

  const hasPipelines = pipelineNames.length > 0;
  const totalPerPipelineN = hasPipelines
    ? runData.pipelines[pipelineNames[0]]?.n ?? "unavailable"
    : 0;

  // Prepare Recharts datasets strictly from actual exported JSON values.
  const accuracyData = useMemo(() => {
    if (!runData?.pipelines) return [];
    return pipelineNames.map((pipe) => {
      const m = runData.pipelines[pipe] || {};
      const acc = Number(m.accuracy || 0) * 100;
      const lo = Number(m.wilson_low ?? m.accuracy ?? 0) * 100;
      const hi = Number(m.wilson_high ?? m.accuracy ?? 0) * 100;
      return {
        pipeline: pipe,
        n: m.n || 0,
        accuracyPct: Number(acc.toFixed(2)),
        ciLowPct: Number(lo.toFixed(2)),
        ciHighPct: Number(hi.toFixed(2)),
        errorRange: [
          Math.max(0, Number((acc - lo).toFixed(2))),
          Math.max(0, Number((hi - acc).toFixed(2))),
        ],
      };
    });
  }, [runData, pipelineNames]);

  const latencyData = useMemo(() => {
    if (!runData?.pipelines) return [];
    return pipelineNames.map((pipe) => {
      const m = runData.pipelines[pipe] || {};
      return {
        pipeline: pipe,
        n: m.n || 0,
        medianMs: m.latency_median_ms ?? 0,
        p95Ms: m.latency_p95_ms ?? 0,
      };
    });
  }, [runData, pipelineNames]);

  const tokensData = useMemo(() => {
    if (!runData?.pipelines) return [];
    return pipelineNames.map((pipe) => {
      const m = runData.pipelines[pipe] || {};
      return {
        pipeline: pipe,
        n: m.n || 0,
        meanInputTokens: m.mean_input_tokens ?? 0,
        meanOutputTokens: m.mean_output_tokens ?? 0,
      };
    });
  }, [runData, pipelineNames]);

  const categoryGroupedData = useMemo(() => {
    if (!runData?.categories) return { rows: [], categoryNotes: [] };
    const catSet = new Set();
    for (const pipe of pipelineNames) {
      for (const cat of Object.keys(runData.categories[pipe] || {})) {
        catSet.add(cat);
      }
    }
    const sortedCats = [...catSet].sort();
    const categoryNotes = [];
    const rows = sortedCats.map((cat) => {
      const row = { category: cat };
      let catN = null;
      for (const pipe of pipelineNames) {
        const cm = runData.categories?.[pipe]?.[cat];
        if (cm) {
          row[pipe] = Number((Number(cm.accuracy || 0) * 100).toFixed(2));
          if (catN === null && cm.n !== undefined) catN = cm.n;
        }
      }
      row.label = catN !== null ? `${cat} (n=${catN})` : cat;
      if (catN !== null) {
        categoryNotes.push({ category: cat, n: catN });
      }
      return row;
    });
    return { rows, categoryNotes };
  }, [runData, pipelineNames]);

  const routeDistData = useMemo(() => {
    const dist = runData?.neuroroute?.route_distribution || {};
    return Object.entries(dist).map(([route, count]) => ({
      route,
      count,
    }));
  }, [runData]);

  const escalationReasonData = useMemo(() => {
    const reasons = runData?.neuroroute?.escalation_reasons || {};
    return Object.entries(reasons).map(([reason, count]) => ({
      reason,
      count,
    }));
  }, [runData]);

  const meta = runData?.meta || null;
  const isMock = meta?.execution_mode === "mock";

  return (
    <div className="space-y-6">
      {/* Header & Run Selector */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">
            Benchmark Dashboard
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Static analysis of exported benchmark runs under{" "}
            <span className="font-mono text-slate-300">frontend/public/data/</span>.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <label htmlFor="run-selector" className="text-xs text-slate-400">
            Exported Run:
          </label>
          <select
            id="run-selector"
            value={selectedFile}
            onChange={(e) => setSelectedFile(e.target.value)}
            disabled={indexLoading || runs.length === 0}
            className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
          >
            {runs.length === 0 ? (
              <option value="">No exported runs available</option>
            ) : (
              runs.map((r) => (
                <option key={r.run_tag} value={r.file}>
                  {r.run_tag} — {r.label} ({r.split}, {r.execution_mode})
                </option>
              ))
            )}
          </select>
        </div>
      </div>

      {/* Loading / Error / Empty states */}
      {(indexLoading || runLoading) && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 text-sm text-slate-300">
          Loading exported benchmark data...
        </div>
      )}

      {(indexError || runError) && (
        <div
          data-testid="dashboard-error-banner"
          className="rounded-2xl border border-rose-500/40 bg-rose-950/30 p-5 text-sm text-rose-200"
        >
          <div className="font-semibold">Unable to load dashboard run data</div>
          <p className="mt-1 text-xs">{indexError || runError}</p>
        </div>
      )}

      {!indexLoading && !indexError && runs.length === 0 && (
        <div
          data-testid="dashboard-empty-banner"
          className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 text-sm text-slate-300"
        >
          No benchmark runs are listed in <span className="font-mono">/data/index.json</span>. Run{" "}
          <span className="font-mono">backend/scripts/export_dashboard_data.py</span> to export a run.
        </div>
      )}

      {runData && meta && (
        <>
          {/* Run Metadata Card */}
          <section
            data-testid="dashboard-meta-card"
            className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5"
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-lg font-semibold text-white">{meta.label || meta.run_tag}</h2>
                <span
                  data-testid="execution-mode-badge"
                  className={`rounded-full px-2.5 py-0.5 text-xs font-bold uppercase tracking-wider ${
                    isMock
                      ? "bg-amber-500 text-slate-950"
                      : "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40"
                  }`}
                >
                  {isMock ? "MOCK" : "LIVE"}
                </span>
                <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-xs text-slate-300">
                  split: {meta.split || "unavailable"}
                </span>
              </div>
              <span className="font-mono text-xs text-slate-400">
                {formatDate(meta.date)}
              </span>
            </div>

            {isMock && (
              <div className="mt-3 rounded-xl border border-amber-500/40 bg-amber-950/30 p-3 text-xs text-amber-200">
                MOCK RUN: Outputs come from deterministic MockLLMClient responses, not real LLM inference.
              </div>
            )}

            <dl className="mt-4 grid gap-3 text-xs sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                <dt className="text-slate-400">Git Commit</dt>
                <dd className="mt-1 truncate font-mono text-slate-200" title={meta.git_commit || ""}>
                  {meta.git_commit || "unavailable"}
                </dd>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                <dt className="text-slate-400">Dataset SHA256</dt>
                <dd
                  className="mt-1 truncate font-mono text-slate-200"
                  title={meta.dataset_sha256 || ""}
                >
                  {meta.dataset_sha256 || "unavailable"}
                </dd>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                <dt className="text-slate-400">LLM Cache & Cost</dt>
                <dd className="mt-1 text-slate-200">
                  Cache:{" "}
                  <strong className="font-mono">
                    {meta.llm_cache_enabled ? "enabled" : "disabled"}
                  </strong>{" "}
                  • Cost:{" "}
                  <span className="text-amber-300">{meta.cost_status || "unavailable"}</span>
                </dd>
              </div>
              <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
                <dt className="text-slate-400">
                  Models per Role ({meta.same_model_all_roles ? "same weights" : "distinct"})
                </dt>
                <dd className="mt-1 font-mono text-[11px] text-slate-200">
                  {Object.keys(meta.models || {}).length > 0
                    ? Object.entries(meta.models)
                        .map(([r, m]) => `${r}=${m || "unset"}`)
                        .join(", ")
                    : "unavailable"}
                </dd>
              </div>
            </dl>
          </section>

          {/* Headline Metrics Table */}
          {!hasPipelines ? (
            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6 text-sm text-slate-400">
              This run contains no pipeline summary records.
            </div>
          ) : (
            <>
              <section className="overflow-x-auto rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
                <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
                  <h2 className="text-base font-semibold text-white">Headline Metrics</h2>
                  <span className="font-mono text-xs text-slate-400">
                    n={totalPerPipelineN} per pipeline
                  </span>
                </div>
                <table className="w-full min-w-[780px] border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-2 pr-4 font-medium">Pipeline</th>
                      <th className="py-2 pr-4 font-medium">Correct / N</th>
                      <th className="py-2 pr-4 font-medium">Accuracy (95% Wilson CI)</th>
                      <th className="py-2 pr-4 font-medium">Median Latency</th>
                      <th className="py-2 pr-4 font-medium">P95 Latency</th>
                      <th className="py-2 pr-4 font-medium">Mean Tokens (In / Out)</th>
                      <th className="py-2 pr-4 font-medium">LLM Calls / Query</th>
                      <th className="py-2 font-medium">Infra Errors</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {pipelineNames.map((pipe) => {
                      const m = runData.pipelines[pipe] || {};
                      const accPct =
                        m.accuracy !== undefined ? `${(Number(m.accuracy) * 100).toFixed(2)}%` : "unavailable";
                      const ciText =
                        m.wilson_low !== undefined && m.wilson_high !== undefined
                          ? `[${(Number(m.wilson_low) * 100).toFixed(1)}%, ${(Number(m.wilson_high) * 100).toFixed(1)}%]`
                          : "[unavailable]";
                      return (
                        <tr key={pipe} className="text-slate-200">
                          <td className="py-2.5 pr-4 font-mono font-semibold text-white">
                            {pipe}
                          </td>
                          <td className="py-2.5 pr-4 font-mono">
                            {m.correct ?? "—"} / {m.n ?? "—"}
                          </td>
                          <td className="py-2.5 pr-4 font-mono">
                            <span className="font-semibold text-sky-300">{accPct}</span>{" "}
                            <span className="text-slate-400">{ciText}</span>
                          </td>
                          <td className="py-2.5 pr-4 font-mono">
                            {fmtNum(m.latency_median_ms)} ms
                          </td>
                          <td className="py-2.5 pr-4 font-mono">
                            {fmtNum(m.latency_p95_ms)} ms
                          </td>
                          <td className="py-2.5 pr-4 font-mono">
                            {m.mean_input_tokens !== null && m.mean_output_tokens !== null
                              ? `${fmtNum(m.mean_input_tokens)} / ${fmtNum(m.mean_output_tokens)}`
                              : "unavailable"}
                          </td>
                          <td className="py-2.5 pr-4 font-mono">
                            {fmtNum(m.llm_calls_per_query, 2)}
                          </td>
                          <td className="py-2.5 font-mono">
                            {m.infra_errors ?? "unavailable"}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </section>

              {/* Six Recharts Charts */}
              <div className="grid gap-6 lg:grid-cols-2">
                {/* 1. Accuracy with 95% Wilson CI Error Bars */}
                <ChartCard
                  title="Accuracy by Pipeline (95% Wilson CI)"
                  sampleNote={`n=${totalPerPipelineN} per pipeline`}
                >
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={accuracyData} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="pipeline" stroke="#94a3b8" fontSize={11} />
                      <YAxis domain={[0, 100]} stroke="#94a3b8" fontSize={11} unit="%" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#0f172a",
                          borderColor: "#334155",
                          fontSize: "12px",
                        }}
                        formatter={(value, _name, props) => [
                          `${value}% (95% CI: ${props.payload.ciLowPct}%–${props.payload.ciHighPct}%, n=${props.payload.n})`,
                          "Accuracy",
                        ]}
                      />
                      <Bar dataKey="accuracyPct" name="Accuracy (%)" radius={[4, 4, 0, 0]}>
                        {accuracyData.map((entry) => (
                          <Cell
                            key={entry.pipeline}
                            fill={PIPELINE_COLORS[entry.pipeline] || "#38bdf8"}
                          />
                        ))}
                        <ErrorBar
                          dataKey="errorRange"
                          width={6}
                          strokeWidth={2}
                          stroke="#f8fafc"
                          direction="y"
                        />
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </ChartCard>

                {/* 2. Median Latency + P95 Latency */}
                <ChartCard
                  title="Median vs. P95 Latency (ms)"
                  sampleNote={`n=${totalPerPipelineN} per pipeline`}
                >
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={latencyData} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="pipeline" stroke="#94a3b8" fontSize={11} />
                      <YAxis stroke="#94a3b8" fontSize={11} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#0f172a",
                          borderColor: "#334155",
                          fontSize: "12px",
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Bar dataKey="medianMs" name="Median Latency (ms)" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="p95Ms" name="P95 Latency (ms)" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </ChartCard>

                {/* 3. Mean Tokens per Query */}
                <ChartCard
                  title="Mean Tokens per Query (Input vs. Output)"
                  sampleNote={`n=${totalPerPipelineN} per pipeline`}
                >
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={tokensData} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="pipeline" stroke="#94a3b8" fontSize={11} />
                      <YAxis stroke="#94a3b8" fontSize={11} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#0f172a",
                          borderColor: "#334155",
                          fontSize: "12px",
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      <Bar
                        dataKey="meanInputTokens"
                        name="Mean Input Tokens"
                        stackId="tokens"
                        fill="#6366f1"
                      />
                      <Bar
                        dataKey="meanOutputTokens"
                        name="Mean Output Tokens"
                        stackId="tokens"
                        fill="#10b981"
                        radius={[4, 4, 0, 0]}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </ChartCard>

                {/* 4. Accuracy by Category and Pipeline */}
                <ChartCard
                  title="Accuracy by Category & Pipeline (%)"
                  sampleNote={
                    categoryGroupedData.categoryNotes.length > 0
                      ? categoryGroupedData.categoryNotes
                          .map((c) => `${c.category}: n=${c.n}`)
                          .join(" | ")
                      : `n=${totalPerPipelineN}`
                  }
                >
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={categoryGroupedData.rows}
                      margin={{ top: 10, right: 20, left: 0, bottom: 10 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                      <XAxis dataKey="label" stroke="#94a3b8" fontSize={10} />
                      <YAxis domain={[0, 100]} stroke="#94a3b8" fontSize={11} unit="%" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "#0f172a",
                          borderColor: "#334155",
                          fontSize: "12px",
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: "11px" }} />
                      {pipelineNames.map((pipe) => (
                        <Bar
                          key={pipe}
                          dataKey={pipe}
                          name={pipe}
                          fill={PIPELINE_COLORS[pipe] || "#38bdf8"}
                          radius={[3, 3, 0, 0]}
                        />
                      ))}
                    </BarChart>
                  </ResponsiveContainer>
                </ChartCard>

                {/* 5. neuroroute_rules Route Distribution */}
                <ChartCard
                  title="neuroroute_rules Route Distribution"
                  sampleNote={`n=${runData.neuroroute?.evaluated_queries ?? 0}`}
                >
                  {routeDistData.length === 0 ? (
                    <div className="flex h-full items-center justify-center text-xs text-slate-400">
                      No route distribution data recorded.
                    </div>
                  ) : (
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={routeDistData}
                        layout="vertical"
                        margin={{ top: 5, right: 20, left: 20, bottom: 5 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis type="number" allowDecimals={false} stroke="#94a3b8" fontSize={11} />
                        <YAxis
                          type="category"
                          dataKey="route"
                          width={245}
                          stroke="#94a3b8"
                          fontSize={10}
                        />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#0f172a",
                            borderColor: "#334155",
                            fontSize: "12px",
                          }}
                        />
                        <Bar dataKey="count" name="Queries" fill="#38bdf8" radius={[0, 4, 4, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  )}
                </ChartCard>

                {/* 6. Escalation Reasons */}
                <ChartCard
                  title="neuroroute_rules Escalation Reasons"
                  sampleNote={`n=${runData.neuroroute?.evaluated_queries ?? 0}, escalated=${
                    runData.neuroroute?.escalated_queries ?? 0
                  }`}
                >
                  {escalationReasonData.length === 0 ? (
                    <div className="flex h-full items-center justify-center text-xs text-slate-400">
                      No escalations recorded in this run (0 / {runData.neuroroute?.evaluated_queries ?? 0}).
                    </div>
                  ) : (
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={escalationReasonData}
                        margin={{ top: 10, right: 20, left: 0, bottom: 10 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                        <XAxis dataKey="reason" stroke="#94a3b8" fontSize={11} />
                        <YAxis allowDecimals={false} stroke="#94a3b8" fontSize={11} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: "#0f172a",
                            borderColor: "#334155",
                            fontSize: "12px",
                          }}
                        />
                        <Bar
                          dataKey="count"
                          name="Escalated Queries"
                          fill="#fbbf24"
                          radius={[4, 4, 0, 0]}
                        />
                      </BarChart>
                    </ResponsiveContainer>
                  )}
                </ChartCard>
              </div>

              {/* How to read this */}
              <section
                data-testid="how-to-read-section"
                className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 text-xs leading-relaxed text-slate-300"
              >
                <h2 className="text-base font-semibold text-white">How to read this</h2>
                <ul className="mt-3 list-disc space-y-2 pl-5">
                  <li>
                    <strong>Split &amp; Sample Sizes:</strong> Results come from the{" "}
                    <span className="font-mono text-white">{meta.split || "unknown"}</span> split
                    with <span className="font-mono text-white">n={totalPerPipelineN}</span>{" "}
                    queries per pipeline
                    {categoryGroupedData.categoryNotes.length > 0 && (
                      <>
                        {" "}
                        (
                        {categoryGroupedData.categoryNotes
                          .map((c) => `${c.category}: n=${c.n}`)
                          .join(", ")}
                        )
                      </>
                    )}
                    .
                  </li>
                  <li>
                    <strong>95% Wilson Interval Widths:</strong> Uncertainty bars reflect finite
                    sample sizes:{" "}
                    {accuracyData
                      .map(
                        (a) =>
                          `${a.pipeline}: ${a.accuracyPct.toFixed(1)}% [${a.ciLowPct.toFixed(
                            1
                          )}%, ${a.ciHighPct.toFixed(1)}%] (width ${(
                            a.ciHighPct - a.ciLowPct
                          ).toFixed(1)} pp)`
                      )
                      .join("; ")}
                    .
                  </li>
                  <li>
                    <strong>Model Configuration:</strong>{" "}
                    {meta.same_model_all_roles
                      ? `meta.same_model_all_roles is true (${Object.values(meta.models || {}).find(Boolean) || "shared model"} across all roles), so differences reflect routing, retrieval, tool use, prompting, and fallback logic rather than comparing stronger vs. weaker model sizes.`
                      : "meta.same_model_all_roles is false; roles use distinct configured models as listed in the metadata card."}
                  </li>
                  <li>
                    <strong>Single Local CPU Latency &amp; Cost Status:</strong> Latencies were
                    measured sequentially on a single local machine and reflect local CPU load,
                    cold/warm caches, and single-stream execution rather than concurrent cloud
                    serving. Monetary dollar cost is reported as{" "}
                    <span className="font-mono text-amber-300">
                      {meta.cost_status || "unavailable"}
                    </span>
                    .
                  </li>
                </ul>
              </section>
            </>
          )}
        </>
      )}
    </div>
  );
}
