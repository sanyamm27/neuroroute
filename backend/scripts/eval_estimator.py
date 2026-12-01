"""Evaluate heuristic estimator behavior and latency on 300 SQuAD dev questions."""

from datetime import datetime, timezone
import json
from pathlib import Path
import random
import statistics
import sys

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.estimator.features import estimate_timed  # noqa: E402

_REPO_ROOT = _BACKEND_DIR.parent
_RAW_PATH = _REPO_ROOT / "data" / "raw" / "squad_dev_v1.1.json"
_OUTPUT_PATH = _REPO_ROOT / "eval" / "results" / "estimator_squad_check.json"
SEED = 42
SAMPLE_SIZE = 300


def collect_questions(raw_path: Path) -> list[str]:
    """Extract all SQuAD dev question strings in deterministic file order."""
    payload = json.loads(raw_path.read_text(encoding="utf-8"))
    questions: list[str] = []
    for article in payload["data"]:
        for para in article["paragraphs"]:
            for qa in para["qas"]:
                questions.append(str(qa["question"]))
    return questions


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute nearest-rank percentile from a non-empty sorted list."""
    idx = max(0, min(len(sorted_values) - 1, int(pct * len(sorted_values)) - 1))
    return sorted_values[idx]


def main() -> int:
    """Sample 300 SQuAD questions, run estimate_timed, and save JSON summary."""
    if not _RAW_PATH.exists():
        print(
            f"ERROR: Raw dataset missing at {_RAW_PATH}. Run download_squad.py first.",
            file=sys.stderr,
        )
        return 1

    all_questions = collect_questions(_RAW_PATH)
    sampled = random.Random(SEED).sample(all_questions, min(SAMPLE_SIZE, len(all_questions)))

    retrieval_count = 0
    tool_count = 0
    tier_counts = {"easy": 0, "moderate": 0, "high_risk": 0}
    latencies: list[float] = []
    needs_tool_examples: list[str] = []
    not_needs_retrieval_examples: list[str] = []

    for question in sampled:
        features, latency_ms = estimate_timed(question)
        latencies.append(latency_ms)
        tier_counts[features.predicted_tier] += 1

        if features.needs_retrieval:
            retrieval_count += 1
        elif len(not_needs_retrieval_examples) < 15:
            not_needs_retrieval_examples.append(question)

        if features.needs_tool:
            tool_count += 1
            if len(needs_tool_examples) < 15:
                needs_tool_examples.append(question)

    n = len(sampled)
    sorted_latencies = sorted(latencies)
    report = {
        "seed": SEED,
        "sample_size": n,
        "date": datetime.now(timezone.utc).isoformat(),
        "needs_retrieval_fraction": round(retrieval_count / n, 4),
        "needs_tool_fraction": round(tool_count / n, 4),
        "tier_fractions": {
            tier: round(count / n, 4) for tier, count in tier_counts.items()
        },
        "latency_ms": {
            "mean": round(statistics.fmean(sorted_latencies), 4),
            "median": round(statistics.median(sorted_latencies), 4),
            "p95": round(_percentile(sorted_latencies, 0.95), 4),
        },
        "needs_tool_examples": needs_tool_examples,
        "not_needs_retrieval_examples": not_needs_retrieval_examples,
    }

    _OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    _OUTPUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Results written to: {_OUTPUT_PATH}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
