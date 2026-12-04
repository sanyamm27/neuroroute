/**
 * Visualizes the actual executed NeuroRoute / baseline pathway as an ordered
 * node graph:
 *   Estimator -> Optional Probe -> Retrieve / Tool -> Generate -> Optional Verify -> Escalation Plans
 * Every node renders step latency, tokens, and error state from trace data.
 */

function formatMs(ms) {
  if (ms === null || ms === undefined || Number.isNaN(Number(ms))) return "—";
  const num = Number(ms);
  return num >= 1000 ? `${(num / 1000).toFixed(2)}s` : `${num.toFixed(1)}ms`;
}

function StepNode({ title, subtitle, latencyMs, inTok, outTok, error, badge, tone = "slate" }) {
  const toneClasses = {
    sky: "border-sky-500/40 bg-sky-950/30",
    indigo: "border-indigo-500/40 bg-indigo-950/30",
    emerald: "border-emerald-500/40 bg-emerald-950/30",
    amber: "border-amber-500/40 bg-amber-950/30",
    rose: "border-rose-500/60 bg-rose-950/50",
    slate: "border-slate-700 bg-slate-900",
  }[error ? "rose" : tone] || "border-slate-700 bg-slate-900";

  return (
    <div className={`min-w-[165px] max-w-[230px] rounded-xl border p-3 shadow-sm ${toneClasses}`}>
      <div className="flex items-start justify-between gap-2">
        <div className="text-xs font-semibold uppercase tracking-wide text-slate-300">
          {title}
        </div>
        {badge && (
          <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-medium text-slate-300">
            {badge}
          </span>
        )}
      </div>
      <div className="mt-1 truncate font-mono text-xs text-white" title={subtitle}>
        {subtitle}
      </div>
      <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-slate-400">
        <span>Lat: {formatMs(latencyMs)}</span>
        {(inTok > 0 || outTok > 0) && (
          <span>
            Tok: {inTok}→{outTok}
          </span>
        )}
      </div>
      {error && (
        <div className="mt-2 rounded bg-rose-950/90 px-2 py-1 text-[11px] text-rose-200">
          {error}
        </div>
      )}
    </div>
  );
}

function Arrow() {
  return (
    <div className="flex items-center self-center text-slate-500" aria-hidden="true">
      <svg className="h-4 w-5" viewBox="0 0 24 16" fill="none">
        <path
          d="M1 8h20m0 0-5-5m5 5-5 5"
          stroke="currentColor"
          strokeWidth="1.8"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    </div>
  );
}

const STEP_TONES = {
  retrieve: "indigo",
  tool: "amber",
  generate: "emerald",
  verify: "sky",
};

/**
 * Accepts either:
 *  - live `Trace` (`plans` + `step_results`, optional `features`, optional `routingOverheadMs`)
 *  - recorded example `plans` (where steps already embed `latency_ms`, `input_tokens`, `output_tokens`, `error`)
 */
export default function PipelineFlowGraph({
  plans = [],
  stepResults = [],
  features = null,
  routingOverheadMs = null,
  probeScore = null,
}) {
  if (!plans || plans.length === 0) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 text-xs text-slate-400">
        No plan graph data available.
      </div>
    );
  }

  // Index live StepResults by (plan_id, step_id) for lookup.
  const resultMap = new Map();
  for (const sr of stepResults || []) {
    resultMap.set(`${sr.plan_id}::${sr.step_id}`, sr);
  }

  const probePlans = plans.filter((p) => p.router_name === "rules_probe");
  const basePlans = plans.filter(
    (p) => p.router_name !== "rules_probe" && p.router_name !== "escalation"
  );
  const escalationPlans = plans.filter((p) => p.router_name === "escalation");

  function renderPlanSteps(plan) {
    const pid = plan.plan_id || "";
    return (plan.steps || []).map((step) => {
      const sr = pid ? resultMap.get(`${pid}::${step.step_id}`) : null;
      const latencyMs = sr ? sr.latency_ms : step.latency_ms;
      const inTok = sr ? sr.input_tokens : step.input_tokens || 0;
      const outTok = sr ? sr.output_tokens : step.output_tokens || 0;
      const error = sr ? sr.error : step.error;
      const label = step.step_id === "probe-1" ? "Probe" : step.type;
      return {
        key: `${plan.version}-${plan.router_name}-${step.step_id}`,
        title: label,
        subtitle: step.component,
        latencyMs,
        inTok,
        outTok,
        error,
        badge: `v${plan.version}`,
        tone: STEP_TONES[step.type] || "slate",
      };
    });
  }

  const primaryNodes = [
    ...(features
      ? [
          {
            key: "estimator",
            title: "Estimator",
            subtitle: `tier: ${features.predicted_tier}`,
            latencyMs: routingOverheadMs,
            inTok: 0,
            outTok: 0,
            error: null,
            badge: `risk ${Number(features.risk_score).toFixed(2)}`,
            tone: "sky",
          },
        ]
      : []),
    ...probePlans.flatMap((p) =>
      renderPlanSteps(p).map((node) => ({
        ...node,
        badge:
          probeScore !== null && probeScore !== undefined
            ? `sim ${Number(probeScore).toFixed(3)}`
            : node.badge,
      }))
    ),
    ...basePlans.flatMap(renderPlanSteps),
  ];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2 overflow-x-auto rounded-xl border border-slate-800 bg-slate-950/60 p-4">
        {primaryNodes.map((node, idx) => {
          const { key, ...stepProps } = node;
          return (
            <div key={key} className="flex items-center gap-2">
              {idx > 0 && <Arrow />}
              <StepNode {...stepProps} />
            </div>
          );
        })}
      </div>

      {escalationPlans.length > 0 && (
        <div className="space-y-2">
          <div className="text-xs font-semibold uppercase tracking-wide text-amber-300">
            Escalation Round{escalationPlans.length > 1 ? "s" : ""}
          </div>
          {escalationPlans.map((escPlan, roundIdx) => {
            const nodes = renderPlanSteps(escPlan);
            return (
              <div
                key={`${escPlan.version}-${roundIdx}`}
                className="rounded-xl border border-amber-500/30 bg-amber-950/20 p-3"
              >
                <div className="mb-2 text-xs text-amber-200/90">
                  <span className="font-semibold">v{escPlan.version}:</span>{" "}
                  {escPlan.route_reason || "Escalation plan"}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  {nodes.map((node, idx) => {
                    const { key, ...stepProps } = node;
                    return (
                      <div key={key} className="flex items-center gap-2">
                        {idx > 0 && <Arrow />}
                        <StepNode {...stepProps} />
                      </div>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
