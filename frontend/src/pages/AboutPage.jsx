/**
 * About Page (/about):
 * Explains problem SNH-AI-02, NeuroRoute's adaptive routing architecture via an
 * inline SVG diagram, plain-language routing mechanics, honest system limitations,
 * repository documentation links, credits, and AI-assistance disclosures.
 */
import { Link } from "react-router-dom";

const REPO_DOCS = [
  { path: "README.md", desc: "Project overview, setup instructions, and repository layout." },
  { path: "docs/ARCHITECTURE.md", desc: "Backend modules, routing pipelines, SQLite schema, and frontend pages." },
  { path: "docs/DECISIONS.md", desc: "Design choices (rules thresholds, estimator, verifier, dashboard export)." },
  { path: "docs/DISCLOSURES.md", desc: "Dataset licensing, synthetic subsets, library credits, and AI assistance." },
  { path: "docs/TASKS.md", desc: "Implementation checklist and milestone verification status." },
  { path: "docs/CHANGELOG.md", desc: "Chronological record of engineering changes and verified test runs." },
];

const LIMITATIONS = [
  {
    title: "Shared Local Model Across Roles",
    detail:
      "In the current benchmark configuration, Ollama serves one local model (llama3.2:3b) across fast, strong, and verifier roles. Observed differences between pipelines therefore measure prompt structure, retrieval, tool use, and escalation logic rather than true capacity scaling across model families.",
  },
  {
    title: "Small Evaluation Samples",
    detail:
      "The tuning split contains 85 queries spread across 6 categories (15–30 items in most buckets, fewer in specialized edge cases). Per-category accuracy carries wide Wilson confidence intervals and should be interpreted directionally rather than as final statistical proof.",
  },
  {
    title: "Heuristic Confidence & Estimator Rules",
    detail:
      "Complexity features, abstention checks, and confidence weights are hand-tuned heuristics rather than calibrated probabilities. Token-cost figures remain marked unavailable until metered provider billing is wired in.",
  },
  {
    title: "LLM Verification Is Not Proof of Correctness",
    detail:
      "The optional verifier checks context grounding with structured JSON output, which can still miss subtle errors or emit malformed JSON (surfaced directly as 'malformed verifier output'). Verification improves risk hygiene on retrieval queries but never constitutes mathematical or clinical proof.",
  },
];

function ArchitectureSvgDiagram() {
  return (
    <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950/60 p-4">
      <svg
        viewBox="0 0 880 250"
        role="img"
        aria-label="NeuroRoute adaptive inference routing architecture diagram"
        className="mx-auto h-auto min-w-[680px] max-w-full"
      >
        <defs>
          <marker
            id="nr-arrow"
            viewBox="0 0 10 10"
            refX="8"
            refY="5"
            markerWidth="6"
            markerHeight="6"
            orient="auto-start-reverse"
          >
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8" />
          </marker>
          <marker
            id="nr-arrow-amber"
            viewBox="0 0 10 10"
            refX="8"
            refY="5"
            markerWidth="6"
            markerHeight="6"
            orient="auto-start-reverse"
          >
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#f59e0b" />
          </marker>
        </defs>

        {/* Stage 1: Query */}
        <rect x="16" y="70" width="120" height="72" rx="10" fill="#0f172a" stroke="#38bdf8" strokeWidth="1.5" />
        <text x="76" y="99" textAnchor="middle" fill="#38bdf8" fontSize="11" fontWeight="700">1. QUERY</text>
        <text x="76" y="118" textAnchor="middle" fill="#e2e8f0" fontSize="11">FastAPI Gateway</text>
        <text x="76" y="133" textAnchor="middle" fill="#94a3b8" fontSize="10">POST /query</text>

        <line x1="136" y1="106" x2="174" y2="106" stroke="#38bdf8" strokeWidth="1.8" markerEnd="url(#nr-arrow)" />

        {/* Stage 2: Estimator + Optional Probe */}
        <rect x="178" y="55" width="150" height="102" rx="10" fill="#0f172a" stroke="#818cf8" strokeWidth="1.5" />
        <text x="253" y="80" textAnchor="middle" fill="#a5b4fc" fontSize="11" fontWeight="700">2. ESTIMATOR</text>
        <text x="253" y="99" textAnchor="middle" fill="#e2e8f0" fontSize="11">Tier, Risk, Difficulty</text>
        <text x="253" y="116" textAnchor="middle" fill="#e2e8f0" fontSize="11">Tool / Retrieval Hints</text>
        <text x="253" y="136" textAnchor="middle" fill="#94a3b8" fontSize="10">+ Dense Probe (&lt;0.60)</text>

        <line x1="328" y1="106" x2="366" y2="106" stroke="#38bdf8" strokeWidth="1.8" markerEnd="url(#nr-arrow)" />

        {/* Stage 3: Rules Router */}
        <rect x="370" y="55" width="146" height="102" rx="10" fill="#0f172a" stroke="#34d399" strokeWidth="1.5" />
        <text x="443" y="80" textAnchor="middle" fill="#6ee7b7" fontSize="11" fontWeight="700">3. RULES ROUTER</text>
        <text x="443" y="99" textAnchor="middle" fill="#e2e8f0" fontSize="11">Calculator Tool</text>
        <text x="443" y="116" textAnchor="middle" fill="#e2e8f0" fontSize="11">Direct Small / Large</text>
        <text x="443" y="135" textAnchor="middle" fill="#e2e8f0" fontSize="11">RAG + Optional Verify</text>

        <line x1="516" y1="106" x2="554" y2="106" stroke="#38bdf8" strokeWidth="1.8" markerEnd="url(#nr-arrow)" />

        {/* Stage 4: Executor */}
        <rect x="558" y="55" width="142" height="102" rx="10" fill="#0f172a" stroke="#38bdf8" strokeWidth="1.5" />
        <text x="629" y="80" textAnchor="middle" fill="#7dd3fc" fontSize="11" fontWeight="700">4. EXECUTOR</text>
        <text x="629" y="99" textAnchor="middle" fill="#e2e8f0" fontSize="11">Plan DAG Runner</text>
        <text x="629" y="116" textAnchor="middle" fill="#e2e8f0" fontSize="11">Latency &amp; Tokens</text>
        <text x="629" y="135" textAnchor="middle" fill="#94a3b8" fontSize="10">Strict Error Capture</text>

        <line x1="700" y1="106" x2="736" y2="106" stroke="#38bdf8" strokeWidth="1.8" markerEnd="url(#nr-arrow)" />

        {/* Stage 5: Confidence & Telemetry */}
        <rect x="740" y="55" width="124" height="102" rx="10" fill="#0f172a" stroke="#f59e0b" strokeWidth="1.5" />
        <text x="802" y="80" textAnchor="middle" fill="#fcd34d" fontSize="11" fontWeight="700">5. CONFIDENCE</text>
        <text x="802" y="99" textAnchor="middle" fill="#e2e8f0" fontSize="11">Return Answer</text>
        <text x="802" y="116" textAnchor="middle" fill="#e2e8f0" fontSize="11">or Bounded Escalate</text>
        <text x="802" y="136" textAnchor="middle" fill="#94a3b8" fontSize="10">Saved to SQLite</text>

        {/* Bounded Escalation Loop */}
        <path
          d="M 802 157 L 802 204 L 443 204 L 443 163"
          fill="none"
          stroke="#f59e0b"
          strokeWidth="1.8"
          strokeDasharray="6 4"
          markerEnd="url(#nr-arrow-amber)"
        />
        <text x="625" y="224" textAnchor="middle" fill="#fbbf24" fontSize="11" fontWeight="600">
          Bounded Escalation Path (low confidence or context-free retry on weak probe)
        </text>
      </svg>
    </div>
  );
}

export default function AboutPage() {
  return (
    <div className="space-y-8">
      {/* Header & Problem Statement */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="rounded bg-sky-500/20 px-2 py-0.5 font-semibold text-sky-300 ring-1 ring-sky-500/40">
            SNH-AI-02
          </span>
          <span className="text-slate-400">SpectoV National Hackathon SNH&apos;26 • AI Track</span>
        </div>
        <h1 className="mt-2 text-2xl font-bold tracking-tight text-white">
          About NeuroRoute
        </h1>
        <p className="mt-3 max-w-3xl text-sm leading-relaxed text-slate-200">
          NeuroRoute addresses problem SNH-AI-02 by dynamically routing each incoming query to the
          lightest inference pathway capable of answering it reliably, avoiding unnecessary latency
          and retrieval overhead on simple prompts. Instead of forcing every request through either a
          single weak model or a heavy retrieval-augmented large pipeline, NeuroRoute combines
          feature estimation, deterministic routing rules, optional retrieval probing, verification,
          and bounded escalation with full per-step SQLite telemetry.
        </p>

        <div className="mt-4 flex flex-wrap gap-2 text-xs">
          <Link
            to="/"
            className="rounded-lg bg-sky-500 px-3 py-1.5 font-semibold text-white hover:bg-sky-400"
          >
            Open Playground
          </Link>
          <Link
            to="/dashboard"
            className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 font-medium text-slate-200 hover:bg-slate-700"
          >
            Inspect Benchmark Dashboard
          </Link>
          <Link
            to="/traces"
            className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 font-medium text-slate-200 hover:bg-slate-700"
          >
            Explore Traces
          </Link>
        </div>
      </section>

      {/* Architecture Diagram */}
      <section className="space-y-3 rounded-2xl border border-slate-800 bg-slate-900/70 p-6">
        <h2 className="text-lg font-semibold text-white">Adaptive Routing Architecture</h2>
        <p className="text-xs text-slate-400">
          Ordered execution flow implemented in <span className="font-mono">backend/app/</span> and
          inspected live across Playground, Compare, and Traces.
        </p>
        <ArchitectureSvgDiagram />
      </section>

      {/* Plain-Language Walkthrough */}
      <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6">
        <h2 className="text-lg font-semibold text-white">How Routing Works</h2>
        <div className="mt-4 grid gap-4 md:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-800 bg-slate-950/50 p-4 text-xs">
            <div className="font-semibold text-sky-300">1. Complexity Estimation</div>
            <p className="mt-1.5 leading-relaxed text-slate-300">
              A lightweight rule-based estimator classifies the query into{" "}
              <span className="font-mono">easy</span>, <span className="font-mono">moderate</span>,
              or <span className="font-mono">high_risk</span> and flags math/tool hints or
              retrieval signals.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-950/50 p-4 text-xs">
            <div className="font-semibold text-indigo-300">2. Optional Dense Probe</div>
            <p className="mt-1.5 leading-relaxed text-slate-300">
              When factual retrieval may help, NeuroRoute runs a fast dense vector probe against the
              local corpus. If top similarity is weak, it avoids polluting the prompt with poor
              context.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-950/50 p-4 text-xs">
            <div className="font-semibold text-emerald-300">3. Plan Execution &amp; Verify</div>
            <p className="mt-1.5 leading-relaxed text-slate-300">
              Simple arithmetic can short-circuit to the calculator tool, straightforward factual or
              general questions run on fast/large generation, and high-risk or RAG answers can run
              a grounded verifier step.
            </p>
          </div>
          <div className="rounded-xl border border-slate-800 bg-slate-950/50 p-4 text-xs">
            <div className="font-semibold text-amber-300">4. Confidence &amp; Escalation</div>
            <p className="mt-1.5 leading-relaxed text-slate-300">
              A confidence check evaluates abstentions, hedging, length, and verifier feedback. Low
              confidence triggers a bounded retry plan (escalation or context-free fallback) rather
              than silent failure.
            </p>
          </div>
        </div>
      </section>

      {/* Honest Limitations */}
      <section className="rounded-2xl border border-amber-500/30 bg-slate-900/70 p-6">
        <h2 className="text-lg font-semibold text-white">Honest Limitations</h2>
        <div className="mt-4 grid gap-4 md:grid-cols-2">
          {LIMITATIONS.map((item) => (
            <div
              key={item.title}
              className="rounded-xl border border-slate-800 bg-slate-950/50 p-4 text-xs"
            >
              <div className="font-semibold text-amber-300">{item.title}</div>
              <p className="mt-1.5 leading-relaxed text-slate-300">{item.detail}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Docs, Credits & Disclosures */}
      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6">
          <h2 className="text-lg font-semibold text-white">Repository Documentation</h2>
          <p className="mt-1 text-xs text-slate-400">
            Reference files tracked in the NeuroRoute repository root and{" "}
            <span className="font-mono">docs/</span> folder:
          </p>
          <ul className="mt-3 space-y-2 text-xs">
            {REPO_DOCS.map((doc) => (
              <li
                key={doc.path}
                className="rounded-lg border border-slate-800 bg-slate-950/50 px-3 py-2"
              >
                <div className="font-mono font-semibold text-sky-300">{doc.path}</div>
                <div className="mt-0.5 text-slate-400">{doc.desc}</div>
              </li>
            ))}
          </ul>
        </section>

        <section className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 text-xs leading-relaxed text-slate-300">
          <h2 className="text-lg font-semibold text-white">Credits &amp; Disclosures</h2>
          <div className="mt-3 space-y-3">
            <div>
              <span className="font-semibold text-white">Developer &amp; Maintainer:</span> Sanyam
              Kumar (SpectoV National Hackathon SNH&apos;26 — SNH-AI-02).
            </div>
            <div>
              <span className="font-semibold text-white">Core Stack &amp; Libraries:</span> FastAPI,
              SQLite, Sentence-Transformers, React 18, Vite, Tailwind CSS, React Router, Recharts,
              and local Ollama inference.
            </div>
            <div>
              <span className="font-semibold text-white">Data &amp; Benchmark Disclosure:</span>{" "}
              Retrieval corpus and portions of benchmark QA draw on public SQuAD v1.1 passages
              alongside carefully curated synthetic math, reasoning, ambiguity, and medical-safety
              prompts documented in <span className="font-mono">docs/DISCLOSURES.md</span>.
            </div>
            <div>
              <span className="font-semibold text-white">AI-Assistance Disclosure:</span> Portions
              of boilerplate UI components, tests, and documentation were drafted with AI coding
              assistant support, then inspected, tested, and verified by the developer.
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
