"""Measure top-1 retrieval similarity distributions for SQuAD vs generic questions.

Note: The 40 generic questions below are a small hand-made probe set for tuning a
provisional threshold, NOT a full evaluation benchmark.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys

import numpy as np

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.config import load_settings  # noqa: E402
from app.retrieval.service import retrieve  # noqa: E402

_REPO_ROOT = _BACKEND_DIR.parent
_RAW_PATH = _REPO_ROOT / "data" / "raw" / "squad_dev_v1.1.json"
_OUTPUT_PATH = _REPO_ROOT / "eval" / "results" / "probe_scores.json"
SEED = 42
SAMPLE_SIZE = 300

# Small hand-made probe set (everyday advice, jokes, how-to, general knowledge;
# NOT derived from SQuAD).
GENERIC_QUESTIONS: tuple[str, ...] = (
    "Tell me a joke about programmers.",
    "Tell me a short clean joke.",
    "How do I boil a soft-boiled egg?",
    "How do I remove a coffee stain from a cotton shirt?",
    "What are three easy vegetarian dinner ideas?",
    "Give me five tips for sleeping better at night.",
    "How do I write a polite follow-up email after an interview?",
    "Why is the sky blue during the day?",
    "Explain how a refrigerator keeps food cold.",
    "What is the difference between baking soda and baking powder?",
    "How do I tie a basic necktie?",
    "Suggest a relaxing weekend hobby I can try at home.",
    "What should I pack for a three-day hiking trip?",
    "How do I clean a cast iron skillet without ruining the seasoning?",
    "Give me three motivational quotes to start the week.",
    "How can I make my morning coffee taste less bitter?",
    "What is a fun icebreaker question for a small team meeting?",
    "Explain the difference between weather and climate in simple words.",
    "How do I fold a fitted bedsheet neatly?",
    "What are good indoor plants for a room with low sunlight?",
    "How do I restart a frozen Windows laptop safely?",
    "Give me a quick five-minute stretching routine for desk workers.",
    "Why do onions make your eyes water when chopping them?",
    "What is a thoughtful birthday gift for someone who loves reading?",
    "How do I create a strong memorable password?",
    "Explain what a leap year is in two sentences.",
    "How can I keep fresh basil alive longer in the kitchen?",
    "Tell me a riddle with its answer.",
    "What are three simple ways to reduce plastic waste at home?",
    "How do I organize a messy desk in ten minutes?",
    "Why does bread rise when baked in an oven?",
    "Suggest three classic mystery novels for a beginner.",
    "How do I check if an avocado is ripe?",
    "What is the difference between a fruit and a vegetable botanically?",
    "Give me a polite way to decline an invitation.",
    "How do I parallel park a car step by step?",
    "Why do cats purr when they are comfortable?",
    "What are the primary and secondary colors in painting?",
    "How can I stay focused while studying for two hours?",
    "Write a short haiku about autumn rain.",
)


def collect_squad_questions(raw_path: Path) -> list[str]:
    """Collect all SQuAD dev question strings in deterministic file order."""
    payload = json.loads(raw_path.read_text(encoding="utf-8"))
    questions: list[str] = []
    for article in payload["data"]:
        for para in article["paragraphs"]:
            for qa in para["qas"]:
                questions.append(str(qa["question"]))
    return questions


def summarize_scores(scores: list[float]) -> dict[str, float | int]:
    """Compute count and requested percentiles for top-1 cosine similarity scores."""
    arr = np.asarray(scores, dtype=np.float64)
    return {
        "count": int(arr.size),
        "p5": round(float(np.percentile(arr, 5)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
    }


def main() -> int:
    """Measure top-1 similarity on 300 SQuAD questions and 40 generic questions."""
    if not _RAW_PATH.exists():
        print(
            f"ERROR: Raw dataset missing at {_RAW_PATH}. Run download_squad.py first.",
            file=sys.stderr,
        )
        return 1

    cfg = load_settings()
    squad_all = collect_squad_questions(_RAW_PATH)
    squad_sample = random.Random(SEED).sample(squad_all, min(SAMPLE_SIZE, len(squad_all)))

    # Warm up index and embedder once before scoring.
    _ = retrieve("warmup", top_k=1, cfg=cfg)

    squad_scores: list[float] = []
    for question in squad_sample:
        res = retrieve(question, top_k=1, cfg=cfg)
        squad_scores.append(res.passages[0].score if res.passages else 0.0)

    generic_items: list[dict[str, float | str]] = []
    generic_scores: list[float] = []
    for question in GENERIC_QUESTIONS:
        res = retrieve(question, top_k=1, cfg=cfg)
        score = res.passages[0].score if res.passages else 0.0
        generic_scores.append(score)
        generic_items.append({"question": question, "top1_score": round(score, 4)})

    squad_summary = summarize_scores(squad_scores)
    generic_summary = summarize_scores(generic_scores)

    squad_p10 = float(squad_summary["p10"])
    generic_p90 = float(generic_summary["p90"])
    generic_p95 = float(generic_summary["p95"])

    if squad_p10 > generic_p90:
        threshold_case = "gap_midpoint_p10_squad_p90_generic"
        recommended_threshold = round((squad_p10 + generic_p90) / 2.0, 4)
    else:
        threshold_case = "overlap_fallback_generic_p95"
        recommended_threshold = round(generic_p95, 4)

    report = {
        "seed": SEED,
        "date": datetime.now(timezone.utc).isoformat(),
        "embedding_model": cfg.embedding_model,
        "squad_group": squad_summary,
        "generic_group": generic_summary,
        "threshold_case": threshold_case,
        "recommended_probe_score_threshold": recommended_threshold,
        "generic_questions": generic_items,
    }

    _OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    _OUTPUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Results written to: {_OUTPUT_PATH}")
    print("SQuAD group:", json.dumps(squad_summary))
    print("Generic group:", json.dumps(generic_summary))
    print(f"Threshold case: {threshold_case} -> PROBE_SCORE_THRESHOLD={recommended_threshold}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
