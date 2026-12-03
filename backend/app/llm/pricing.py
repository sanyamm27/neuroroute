"""Notional per-token cost calculation keyed by model role."""

import json
import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

_PRICING_FILE = Path(__file__).with_name("pricing.json")
_placeholder_warned = False


def load_price_table(path: Path = _PRICING_FILE) -> dict[str, dict[str, float]]:
    """Load the role-keyed notional price table from JSON, ignoring metadata keys."""
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return {
        role: {
            "input_per_1m_tokens": float(rates["input_per_1m_tokens"]),
            "output_per_1m_tokens": float(rates["output_per_1m_tokens"]),
        }
        for role, rates in raw.items()
        if not role.startswith("_")
    }


def is_placeholder_pricing(
    price_table: Optional[dict[str, dict[str, float]]] = None,
) -> bool:
    """Return True if all configured roles in the price table have 0.0 rates."""
    table = price_table if price_table is not None else load_price_table()
    return all(
        rates["input_per_1m_tokens"] == 0.0 and rates["output_per_1m_tokens"] == 0.0
        for rates in table.values()
    )


def _warn_if_placeholder(table: dict[str, dict[str, float]]) -> None:
    """Emit a one-time warning when the default price table contains only placeholder zeros."""
    global _placeholder_warned
    if _placeholder_warned:
        return

    if is_placeholder_pricing(table):
        logger.warning(
            "Notional price table in pricing.json still contains placeholder zeros; "
            "cost metrics will be 0.0 until updated."
        )
        _placeholder_warned = True


def compute_cost(
    role: str,
    input_tokens: int,
    output_tokens: int,
    price_table: Optional[dict[str, dict[str, float]]] = None,
) -> float:
    """Compute notional USD cost for a role given input and output token counts."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative.")

    if price_table is None:
        table = load_price_table()
        _warn_if_placeholder(table)
    else:
        table = price_table

    if role not in table:
        raise ValueError(f"Unknown LLM role in price table: {role!r}")

    rates = table[role]
    input_cost = (input_tokens / 1_000_000) * float(rates["input_per_1m_tokens"])
    output_cost = (output_tokens / 1_000_000) * float(rates["output_per_1m_tokens"])
    return input_cost + output_cost
