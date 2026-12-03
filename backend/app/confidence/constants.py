"""Constants, signal weights, caps, and thresholds for heuristic confidence checks."""

# Tier-specific confidence thresholds (when Features is absent, use DEFAULT).
TIER_CONFIDENCE_THRESHOLDS: dict[str, float] = {
    "easy": 0.50,
    "moderate": 0.65,
    "high_risk": 0.75,
}
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.65

# Tool-backed scoring weights and caps.
TOOL_WEIGHTS: dict[str, float] = {
    "execution_ok": 0.30,
    "answer_completeness": 0.15,
    "tool_ok": 0.25,
    "tool_number_grounded": 0.30,
}
UNVERIFIED_TOOL_CAP: float = 0.90
UNGROUNDED_TOOL_CAP: float = 0.45
TOOL_FAILURE_CAP: float = 0.15

# Retrieval-backed scoring weights and caps.
# Similarity alone cannot prove factual correctness; overlap carries higher weight.
RETRIEVAL_WEIGHTS: dict[str, float] = {
    "execution_ok": 0.20,
    "answer_completeness": 0.15,
    "retrieval_similarity": 0.25,
    "retrieval_overlap": 0.40,
}
UNVERIFIED_RETRIEVAL_CAP: float = 0.80
ABSTENTION_CAP: float = 0.30
MISSING_RETRIEVAL_CAP: float = 0.35

# Ungrounded (no retrieval, no tool) weights and caps.
NO_EVIDENCE_WEIGHTS: dict[str, float] = {
    "execution_ok": 0.25,
    "answer_completeness": 0.30,
}
NO_EVIDENCE_CAP: float = 0.60
HIGH_RISK_NO_EVIDENCE_PENALTY: float = 0.10

# Verifier blending and caps.
VERIFIED_CAP: float = 0.95
VERIFIER_PARTIAL_CAP: float = 0.72
VERIFIER_UNVERIFIED_CAP: float = 0.55
VERIFIER_INSUFFICIENT_CAP: float = 0.40
VERIFIER_CONTRADICTED_CAP: float = 0.15
VERIFIER_UNAVAILABLE_PENALTY: float = 0.10
VERIFIER_UNAVAILABLE_CAP: float = 0.60

FAILED_EXECUTION_CAP: float = 0.15

# Canonical abstention cues retained for transparency and direct inspection.
# Matching uses contraction normalization and meta-refusal patterns below so
# unquoted first-person/context refusals are caught without matching third-person prose.
ABSTENTION_PHRASES: tuple[str, ...] = (
    "i could not find",
    "i cannot find",
    "i am not aware",
    "i do not know",
    "i am not sure",
    "i do not have enough information",
    "cannot find it in the provided context",
    "context does not contain",
    "context does not mention",
    "not mentioned in the provided context",
    "answer is not provided in the context",
    "unable to answer",
    "cannot answer",
    "not enough information",
    "insufficient information",
)

# Contraction expansions normalized before checking abstention patterns.
ABSTENTION_CONTRACTIONS: tuple[tuple[str, str], ...] = (
    ("couldn't", "could not"),
    ("can't", "cannot"),
    ("can not", "cannot"),
    ("don't", "do not"),
    ("doesn't", "does not"),
    ("didn't", "did not"),
    ("isn't", "is not"),
    ("aren't", "are not"),
    ("wasn't", "was not"),
    ("weren't", "were not"),
    ("won't", "will not"),
    ("haven't", "have not"),
    ("hasn't", "has not"),
    ("i'm", "i am"),
)

# Meta-refusal regexes anchored to first-person assistant statements, context/document
# negations, or short fragment refusals (checked after stripping quoted spans).
ABSTENTION_PATTERNS: tuple[str, ...] = (
    r"\b(?:i|we)\s+(?:do\s+not\s+know|am\s+not\s+sure|are\s+not\s+sure|am\s+not\s+aware|are\s+not\s+aware)\b",
    r"\b(?:i|we)\s+(?:could\s+not|cannot|did\s+not|am\s+unable\s+to|are\s+unable\s+to)\s+(?:find|answer|locate|determine|confirm|verify)\b",
    r"\b(?:i|we)\s+(?:do\s+not|lack)\s+have\s+(?:enough|sufficient|any)\s+information\b",
    r"\b(?:cannot|could\s+not)\s+find\s+it\s+in\s+the\s+(?:provided\s+|given\s+)?(?:context|passage|document|text)\b",
    r"\b(?:the\s+)?(?:provided\s+|given\s+)?(?:context|passage|passages|document|text|article|source|sources)\s+(?:does\s+not|did\s+not)\s+(?:contain|mention|include|provide|state|specify|answer|have)\b",
    r"\b(?:not|no)\s+(?:mentioned|provided|stated|included|found|available|contained|given)\s+(?:in|within)\s+the\s+(?:provided\s+|given\s+)?(?:context|passage|passages|document|text|article|source|sources)\b",
    r"\b(?:the\s+)?(?:answer|this\s+information|that\s+information|exact\s+answer)\s+is\s+not\s+(?:provided|mentioned|available|stated|known|present)\b",
    r"\bthere\s+is\s+(?:not\s+enough|insufficient|no)\s+information\b",
    r"(?:^|[.!?\n;]\s*)(?:sorry,?\s+|unfortunately,?\s+)?(?:unable\s+to\s+(?:answer|find|verify)|cannot\s+answer|could\s+not\s+find|insufficient\s+information|not\s+enough\s+information|no\s+information\s+(?:found|available|provided))\b",
    r"\b(?:cannot|unable\s+to)\s+answer\s+(?:this|the)\s+question\b",
)

STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "are",
        "was",
        "were",
        "with",
        "that",
        "this",
        "from",
        "have",
        "has",
        "had",
        "not",
        "but",
        "you",
        "your",
        "its",
        "into",
        "about",
        "than",
        "then",
        "they",
        "them",
        "their",
        "there",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "can",
        "could",
        "would",
        "should",
    }
)
