"""Optional deterministic response cache for OpenAI-compatible LLM requests."""

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from app.llm.base import LLMResponse


def build_cache_key(
    *,
    base_url: str,
    role: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
) -> str:
    """Compute a deterministic SHA-256 key from request parameters."""
    canonical = json.dumps(
        {
            "base_url": base_url.rstrip("/"),
            "role": role,
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ResponseCache:
    """Deterministic in-memory and optional disk-backed LLM response cache."""

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self.cache_dir = cache_dir
        self._memory: dict[str, LLMResponse] = {}
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> Optional[LLMResponse]:
        """Return a cached successful LLMResponse with latency_ms zeroed, or None."""
        cached = self._memory.get(key)
        if cached is None and self.cache_dir is not None:
            path = self.cache_dir / f"{key}.json"
            if path.exists():
                cached = LLMResponse.model_validate_json(
                    path.read_text(encoding="utf-8")
                )
                self._memory[key] = cached

        if cached is None or cached.error is not None:
            return None
        # Zero latency_ms on cache hits so cached calls never mimic live latency.
        return cached.model_copy(update={"latency_ms": 0.0})

    def put(self, key: str, response: LLMResponse) -> None:
        """Store a successful LLMResponse; failed responses are never cached."""
        if response.error is not None:
            return
        self._memory[key] = response
        if self.cache_dir is not None:
            path = self.cache_dir / f"{key}.json"
            path.write_text(response.model_dump_json() + "\n", encoding="utf-8")


def clear_cache_dir(cache_dir: Path) -> int:
    """Remove cached JSON entries from disk (utility for manual maintenance)."""
    if not cache_dir.exists():
        return 0
    removed = 0
    for item in cache_dir.glob("*.json"):
        item.unlink()
        removed += 1
    return removed
