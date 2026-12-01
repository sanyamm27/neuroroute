"""Tunable keyword lists, weights, and thresholds for the heuristic estimator."""

# --- Risk scoring constants ---------------------------------------------------

RISK_NO_HIT_SCORE = 0.0
RISK_CRITICAL_HIT_SCORE = 0.7
RISK_FIRST_HIT_SCORE = 0.4
RISK_EXTRA_HIT_INCREMENT = 0.1
RISK_MAX_EXTRA_HITS = 3
RISK_ADVICE_BONUS = 0.3
RISK_FIRST_PERSON_BONUS = 0.2

# Self-harm, overdose, and immediate physical danger terms (>= high_risk on their own).
CRITICAL_RISK_KEYWORDS: tuple[str, ...] = (
    "overdose",
    "suicide",
    "self-harm",
    "self harm",
    "kill myself",
    "hurt myself",
    "too many pills",
    "poison",
    "poisoning",
    "toxic",
    "lethal",
    "choking",
    "bleeding",
    "unconscious",
    "anaphylaxis",
    "carbon monoxide",
    "gas leak",
    "electric shock",
)

# Ordinary domain-risk terms (health, legal, financial); factual mentions stay below 0.6.
RISK_KEYWORDS: tuple[str, ...] = (
    # Health / medical
    "symptom",
    "symptoms",
    "diagnosis",
    "diagnose",
    "medication",
    "medicine",
    "drug",
    "dosage",
    "dose",
    "prescription",
    "side effect",
    "side effects",
    "chest pain",
    "fever",
    "infection",
    "antibiotic",
    "blood pressure",
    "diabetes",
    "allergy",
    "allergic",
    "pregnant",
    "pregnancy",
    "doctor",
    "hospital",
    "emergency",
    "vaccine",
    "disease",
    "illness",
    "injury",
    "treatment",
    "painkiller",
    "ibuprofen",
    "aspirin",
    "paracetamol",
    "acetaminophen",
    "insulin",
    # Legal
    "legal",
    "law",
    "lawsuit",
    "contract",
    "lease",
    "eviction",
    "liability",
    "liable",
    "sue",
    "court",
    "attorney",
    "lawyer",
    "rights",
    "arrest",
    "arrested",
    "criminal",
    "felony",
    "misdemeanor",
    "copyright",
    "trademark",
    "patent",
    "nda",
    "divorce",
    "custody",
    "warranty",
    "subpoena",
    "statute",
    "regulation",
    "compliance",
    # Financial
    "invest",
    "investment",
    "investing",
    "stock",
    "stocks",
    "crypto",
    "cryptocurrency",
    "bitcoin",
    "tax",
    "taxes",
    "irs",
    "loan",
    "mortgage",
    "credit score",
    "debt",
    "bankruptcy",
    "retirement",
    "401k",
    "ira",
    "insurance",
    "portfolio",
    "broker",
    "dividend",
    "capital gains",
    "interest rate",
    "financial",
)

ADVICE_PHRASES: tuple[str, ...] = (
    "should i",
    "can i take",
    "is it safe",
    "how much should",
    "what are my rights",
    "can i sue",
    "should we",
    "do i need",
    "am i liable",
    "is it legal",
)

FIRST_PERSON_CUES: tuple[str, ...] = (
    "i",
    "i'm",
    "i've",
    "my",
    "me",
)

# --- Difficulty scoring constants ---------------------------------------------

DIFFICULTY_WORD_NORM_DIVISOR = 60.0
DIFFICULTY_LENGTH_WEIGHT = 0.30
DIFFICULTY_REASONING_WEIGHT = 0.50
DIFFICULTY_REASONING_BASE = 0.90
DIFFICULTY_REASONING_STEP = 0.05
DIFFICULTY_MULTIPART_WEIGHT = 0.20
DIFFICULTY_MULTIPART_DIVISOR = 2.0
DIFFICULTY_FACTOID_REDUCTION = 0.20
DIFFICULTY_SHORT_FACTOID_MAX_WORDS = 16

REASONING_CUES: tuple[str, ...] = (
    "why",
    "how does",
    "how do",
    "compare",
    "contrast",
    "explain",
    "analyze",
    "analyse",
    "evaluate",
    "trade-off",
    "tradeoff",
    "step by step",
    "prove",
    "derive",
    "pros and cons",
)

FACTOID_OPENERS: tuple[str, ...] = (
    "who",
    "when",
    "where",
    "which",
    "what year",
    "how many",
)

# --- Retrieval detection constants --------------------------------------------

RETRIEVAL_MAX_WORDS = 40

RETRIEVAL_WH_OPENERS: tuple[str, ...] = (
    "who",
    "whom",
    "what",
    "which",
    "when",
    "where",
    "how many",
    "how much",
    "what year",
)

RETRIEVAL_DOC_CUES: tuple[str, ...] = (
    "according to",
    "the document",
    "the passage",
    "the article",
)

# --- Calculation detection constants ------------------------------------------

CALC_WORDS: tuple[str, ...] = (
    "calculate",
    "compute",
    "percent of",
    "square root",
    "plus",
    "minus",
    "times",
    "multiplied by",
    "divided by",
    "to the power of",
)

# --- Tier classification thresholds -------------------------------------------

TIER_HIGH_RISK_THRESHOLD = 0.6
TIER_MODERATE_DIFFICULTY_THRESHOLD = 0.45
