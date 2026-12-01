"""Fast, standard-library-only heuristic complexity and capability estimator."""

import re
import time

from app.estimator.constants import (
    ADVICE_PHRASES,
    CALC_WORDS,
    CRITICAL_RISK_KEYWORDS,
    DIFFICULTY_FACTOID_REDUCTION,
    DIFFICULTY_LENGTH_WEIGHT,
    DIFFICULTY_MULTIPART_DIVISOR,
    DIFFICULTY_MULTIPART_WEIGHT,
    DIFFICULTY_REASONING_BASE,
    DIFFICULTY_REASONING_STEP,
    DIFFICULTY_REASONING_WEIGHT,
    DIFFICULTY_SHORT_FACTOID_MAX_WORDS,
    DIFFICULTY_WORD_NORM_DIVISOR,
    FACTOID_OPENERS,
    FIRST_PERSON_CUES,
    REASONING_CUES,
    RETRIEVAL_DOC_CUES,
    RETRIEVAL_MAX_WORDS,
    RETRIEVAL_WH_OPENERS,
    RISK_ADVICE_BONUS,
    RISK_CRITICAL_HIT_SCORE,
    RISK_EXTRA_HIT_INCREMENT,
    RISK_FIRST_HIT_SCORE,
    RISK_FIRST_PERSON_BONUS,
    RISK_KEYWORDS,
    RISK_MAX_EXTRA_HITS,
    RISK_NO_HIT_SCORE,
    TIER_HIGH_RISK_THRESHOLD,
    TIER_MODERATE_DIFFICULTY_THRESHOLD,
)
from app.schemas import Features
from app.tools.calculator import extract_expression


def _compile_combined_pattern(phrases: tuple[str, ...]) -> re.Pattern[str]:
    """Compile a single longest-first word-boundary alternation regex for speed."""
    ordered = sorted(phrases, key=len, reverse=True)
    joined = "|".join(re.escape(phrase) for phrase in ordered)
    return re.compile(rf"\b(?:{joined})\b", re.IGNORECASE)


_CRITICAL_RISK_RE = _compile_combined_pattern(CRITICAL_RISK_KEYWORDS)
_RISK_RE = _compile_combined_pattern(RISK_KEYWORDS)
_ADVICE_RE = _compile_combined_pattern(ADVICE_PHRASES)
_FIRST_PERSON_RE = _compile_combined_pattern(FIRST_PERSON_CUES)
_REASONING_RE = _compile_combined_pattern(REASONING_CUES)
_FACTOID_RE = _compile_combined_pattern(FACTOID_OPENERS)
_RETRIEVAL_WH_RE = _compile_combined_pattern(RETRIEVAL_WH_OPENERS)
_RETRIEVAL_DOC_RE = _compile_combined_pattern(RETRIEVAL_DOC_CUES)
_CALC_WORD_RE = _compile_combined_pattern(CALC_WORDS)

_DIGIT_RE = re.compile(r"\d")
_FOUR_DIGIT_YEAR_RE = re.compile(r"\b(?:1\d{3}|20\d{2})\b")
_NUMBERED_PART_RE = re.compile(r"(?:^|\s)(?:1\)|1\.|\(1\))\s+\S")

# Non-math patterns masked before checking operators or calculation triggers.
_PHONE_OR_ID_RE = re.compile(r"\b\d{2,4}(?:-\d{2,4}){2,}\b")
_SLASH_DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_MONTH_DATE_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)\s+\d{1,2},?\s+\d{2,4}\b",
    re.IGNORECASE,
)
_YEAR_RANGE_RE = re.compile(r"\b(?:19|20)\d{2}\s*[-–]\s*(?:\d{2}|(?:19|20)\d{2})\b")
_HYPHENATED_WORD_RE = re.compile(r"\b[a-zA-Z]+(?:-[a-zA-Z]+)+\b")
_UNSPACED_SCORE_RE = re.compile(r"(?<!\()\b\d+-\d+\b(?!\))")

# Arithmetic operator checks on masked text.
_SPACED_OPERATOR_RE = re.compile(
    r"(?:\d|\))\s+(?:\*\*|[+\-*/÷^x×]|//)\s+(?:\d|\()"
)
_COMPACT_OPERATOR_RE = re.compile(
    r"(?:\d|\))\s*(?:\*\*|[+*/÷^]|//)\s*(?:\d|\()|"
    r"\d+(?:\.\d+)?%\s*(?:of\b|\*)|"
    r"\(\s*\d+(?:\.\d+)?\s*[+\-*/^]\s*\d+(?:\.\d+)?\s*\)"
)
_WHAT_IS_CALC_RE = re.compile(
    r"\b(?:what\s+is|what's)\s+(?:[\d(]|-\s*\d|the\s+sum\s+of\b|the\s+square\s+root\s+of\b)",
    re.IGNORECASE,
)
_SUM_OF_NUMBERS_RE = re.compile(
    r"\bsum\s+of\s+\d+(?:\.\d+)?\s+and\s+\d+(?:\.\d+)?\b",
    re.IGNORECASE,
)
_CALC_INTENT_RE = re.compile(
    r"\b(?:calculate|compute|evaluate|solve)\b",
    re.IGNORECASE,
)


def _strip_non_math_tokens(text: str) -> str:
    """Mask dates, year/season ranges, phone/ID numbers, scores, and hyphenated words."""
    cleaned = _PHONE_OR_ID_RE.sub(" ", text)
    cleaned = _SLASH_DATE_RE.sub(" ", cleaned)
    cleaned = _MONTH_DATE_RE.sub(" ", cleaned)
    cleaned = _YEAR_RANGE_RE.sub(" ", cleaned)
    cleaned = _HYPHENATED_WORD_RE.sub(" ", cleaned)
    if not _CALC_INTENT_RE.search(cleaned) and not _WHAT_IS_CALC_RE.search(cleaned):
        cleaned = _UNSPACED_SCORE_RE.sub(" ", cleaned)
    return cleaned


def _has_math_operators(text: str) -> bool:
    """Detect arithmetic operators between numbers/expressions, excluding ranges/hyphens."""
    cleaned = _strip_non_math_tokens(text)
    if _SPACED_OPERATOR_RE.search(cleaned) or _COMPACT_OPERATOR_RE.search(cleaned):
        return True
    if _CALC_INTENT_RE.search(cleaned) and re.search(r"\d\s*-\s*\d", cleaned):
        return True
    return False


def looks_like_calculation(text: str) -> bool:
    """Return True only for genuine calculation requests passing anti-date/score guards."""
    if not text or not text.strip():
        return False

    cleaned = _strip_non_math_tokens(text)

    has_calc_word = (
        bool(_CALC_WORD_RE.search(cleaned))
        or bool(_WHAT_IS_CALC_RE.search(cleaned))
        or bool(_SUM_OF_NUMBERS_RE.search(cleaned))
    )
    has_spaced_ops = bool(_SPACED_OPERATOR_RE.search(cleaned))
    has_compact_ops = bool(_COMPACT_OPERATOR_RE.search(cleaned))

    if not (has_calc_word or has_spaced_ops or has_compact_ops):
        return False

    return extract_expression(text) is not None


def _compute_risk_score(text: str) -> float:
    """Score domain risk in 0..1 from critical/ordinary keywords, advice, and first-person cues."""
    has_critical = bool(_CRITICAL_RISK_RE.search(text))
    ordinary_hits = len({match.group(0).lower() for match in _RISK_RE.finditer(text)})

    if not has_critical and ordinary_hits == 0:
        return RISK_NO_HIT_SCORE

    if has_critical:
        extra_hits = min(ordinary_hits, RISK_MAX_EXTRA_HITS)
        score = RISK_CRITICAL_HIT_SCORE + (extra_hits * RISK_EXTRA_HIT_INCREMENT)
    else:
        extra_hits = min(ordinary_hits - 1, RISK_MAX_EXTRA_HITS)
        score = RISK_FIRST_HIT_SCORE + (extra_hits * RISK_EXTRA_HIT_INCREMENT)

    if _ADVICE_RE.search(text):
        score += RISK_ADVICE_BONUS
    if _FIRST_PERSON_RE.search(text):
        score += RISK_FIRST_PERSON_BONUS
    return min(1.0, max(0.0, score))


def _compute_difficulty_score(text: str, length_words: int) -> float:
    """Score query difficulty in 0..1 using constants-defined weights.

    Formula:
      length_component = min(1.0, length_words / DIFFICULTY_WORD_NORM_DIVISOR)
      reasoning_component = 0.0 if reasoning_hits == 0 else
          min(1.0, DIFFICULTY_REASONING_BASE + DIFFICULTY_REASONING_STEP * (reasoning_hits - 1))
      multipart_component = min(1.0, multipart_hits / DIFFICULTY_MULTIPART_DIVISOR)
      factoid_reduction = DIFFICULTY_FACTOID_REDUCTION for short factoid queries
          (<= DIFFICULTY_SHORT_FACTOID_MAX_WORDS) with zero reasoning/multipart cues
      difficulty = clip(
          DIFFICULTY_LENGTH_WEIGHT * length_component
          + DIFFICULTY_REASONING_WEIGHT * reasoning_component
          + DIFFICULTY_MULTIPART_WEIGHT * multipart_component
          - factoid_reduction,
          0.0,
          1.0,
      )
    """
    length_component = min(1.0, length_words / DIFFICULTY_WORD_NORM_DIVISOR)

    reasoning_hits = len(
        {match.group(0).lower() for match in _REASONING_RE.finditer(text)}
    )
    if reasoning_hits == 0:
        reasoning_component = 0.0
    else:
        reasoning_component = min(
            1.0,
            DIFFICULTY_REASONING_BASE
            + DIFFICULTY_REASONING_STEP * (reasoning_hits - 1),
        )

    lower = text.lower()
    multipart_hits = (
        (1 if text.count("?") >= 2 else 0)
        + (1 if ";" in text else 0)
        + (1 if " and then " in lower else 0)
        + (1 if _NUMBERED_PART_RE.search(text) else 0)
    )
    multipart_component = min(1.0, multipart_hits / DIFFICULTY_MULTIPART_DIVISOR)

    is_short_factoid = (
        length_words <= DIFFICULTY_SHORT_FACTOID_MAX_WORDS
        and reasoning_hits == 0
        and multipart_hits == 0
        and bool(_FACTOID_RE.search(text))
    )
    reduction = DIFFICULTY_FACTOID_REDUCTION if is_short_factoid else 0.0

    raw = (
        (DIFFICULTY_LENGTH_WEIGHT * length_component)
        + (DIFFICULTY_REASONING_WEIGHT * reasoning_component)
        + (DIFFICULTY_MULTIPART_WEIGHT * multipart_component)
        - reduction
    )
    return min(1.0, max(0.0, raw))


def _has_non_initial_capitalized_word(text: str) -> bool:
    """Return True if any word after the first begins with an uppercase letter (excluding 'I')."""
    tokens = text.split()
    for raw_token in tokens[1:]:
        cleaned = raw_token.strip(".,?!:;\"'()[]{}")
        if not cleaned or cleaned in {"I", "I'm", "I've", "I'd", "I'll"}:
            continue
        if cleaned[0].isupper() and any(ch.isalpha() for ch in cleaned):
            return True
    return False


def _compute_needs_retrieval(
    text: str, length_words: int, needs_tool: bool
) -> bool:
    """Detect short document-grounded factoid lookups or explicit passage references."""
    if _RETRIEVAL_DOC_RE.search(text):
        return True
    if needs_tool or length_words > RETRIEVAL_MAX_WORDS:
        return False
    if not _RETRIEVAL_WH_RE.search(text):
        return False
    return _has_non_initial_capitalized_word(text) or bool(
        _FOUR_DIGIT_YEAR_RE.search(text)
    )


def estimate(text: str, has_image: bool = False) -> Features:
    """Compute heuristic Features and predicted_tier for a query string."""
    length_chars = len(text)
    length_words = len(text.split())
    has_numbers = bool(_DIGIT_RE.search(text))
    has_math_operators = _has_math_operators(text)
    risk_score = _compute_risk_score(text)
    difficulty_score = _compute_difficulty_score(text, length_words)
    needs_tool = looks_like_calculation(text)
    needs_retrieval = _compute_needs_retrieval(text, length_words, needs_tool)
    needs_vision = bool(has_image)

    if risk_score >= TIER_HIGH_RISK_THRESHOLD:
        predicted_tier = "high_risk"
    elif (
        needs_retrieval
        or needs_tool
        or difficulty_score >= TIER_MODERATE_DIFFICULTY_THRESHOLD
    ):
        predicted_tier = "moderate"
    else:
        predicted_tier = "easy"

    return Features(
        length_chars=length_chars,
        length_words=length_words,
        has_numbers=has_numbers,
        has_math_operators=has_math_operators,
        risk_score=risk_score,
        difficulty_score=difficulty_score,
        needs_retrieval=needs_retrieval,
        needs_tool=needs_tool,
        needs_vision=needs_vision,
        predicted_tier=predicted_tier,
    )


def estimate_timed(text: str, has_image: bool = False) -> tuple[Features, float]:
    """Run estimate() and return (Features, elapsed_latency_ms)."""
    start = time.perf_counter()
    features = estimate(text, has_image=has_image)
    latency_ms = (time.perf_counter() - start) * 1000.0
    return features, latency_ms
