"""Thresholds and per-tier compute budgets for the rules-based router."""

# Difficulty thresholds distinguishing small, medium, and large generation paths.
DIFFICULTY_MEDIUM = 0.45
DIFFICULTY_LARGE = 0.70

# PROVISIONAL retrieval probe similarity threshold derived from eval/results/probe_scores.json
# (midpoint between SQuAD 10th percentile 0.4168 and generic 90th percentile 0.3870).
# Re-tune on the benchmark tuning split in a later task.
PROBE_SCORE_THRESHOLD = 0.4019

# Per-tier default compute budgets attached to Plans and enforced by escalation.
# Token and latency limits reflect Task 14E.1B adjustments for local CPU inference
# so probe-promoted RAG steps and high-risk verification are not prematurely blocked;
# cost ceilings remain unchanged.
TIER_BUDGETS: dict[str, dict[str, float | int]] = {
    "easy": {
        "max_tokens": 768,
        "max_latency_ms": 25000,
        "max_cost": 0.02,
    },
    "moderate": {
        "max_tokens": 1536,
        "max_latency_ms": 40000,
        "max_cost": 0.05,
    },
    "high_risk": {
        "max_tokens": 2048,
        "max_latency_ms": 45000,
        "max_cost": 0.20,
    },
}
