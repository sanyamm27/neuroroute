"""Configurable bounds, model upgrade ladder, and conservative budget reserves."""

# Default escalation limits (overrideable via Settings / MAX_ESCALATIONS).
DEFAULT_MAX_ESCALATIONS: int = 2

# Ordered model upgrade progression restricted to supported executor components.
MODEL_UPGRADE_ORDER: tuple[str, ...] = ("small_llm", "medium_llm", "large_llm")

# Mapping from executor component identifiers and role names to canonical LLM roles.
COMPONENT_TO_ROLE: dict[str, str] = {
    "small_llm": "small",
    "medium_llm": "medium",
    "large_llm": "large",
    "verifier_llm": "verifier",
    "small": "small",
    "medium": "medium",
    "large": "large",
    "verifier": "verifier",
}

# Loopback hostnames normalized to "localhost" when comparing model endpoints.
LOCAL_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})

# Minimum per-step resource reserves checked before allowing an escalation step.
MIN_STEP_TOKEN_RESERVE: dict[str, int] = {
    "retrieve": 0,
    "tool": 0,
    "generate": 32,
    "verify": 24,
}
MIN_STEP_LATENCY_RESERVE_MS: dict[str, float] = {
    "retrieve": 5.0,
    "tool": 1.0,
    "generate": 20.0,
    "verify": 10.0,
}
MIN_STEP_COST_RESERVE: dict[str, float] = {
    "retrieve": 0.0,
    "tool": 0.0,
    "generate": 0.0001,
    "verify": 0.00005,
}

# Conservative token reserve charged when a failed LLM/verify step omitted token usage.
MISSING_TELEMETRY_TOKEN_RESERVE: int = 64

# Conservative notional USD per 1M tokens used ONLY for placeholder-pricing budget checks
# (never written into Trace.total_cost).
CONSERVATIVE_PLACEHOLDER_COST_PER_1M: float = 1.0
