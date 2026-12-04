"""Provider-agnostic OpenAI-compatible HTTP client built on httpx."""

import logging
import math
from pathlib import Path
import time
from typing import Any, Optional

import httpx

from app.llm.base import LLMResponse
from app.llm.cache import ResponseCache, build_cache_key
from app.llm.pricing import compute_cost

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def _sanitize_error(message: str, api_key: str) -> str:
    """Ensure API keys never leak into error strings."""
    if api_key:
        return message.replace(api_key, "[REDACTED]")
    return message


def _estimate_tokens(text: str) -> int:
    """Approximate token count as len(text) / 4 rounded up."""
    if not text:
        return 0
    return math.ceil(len(text) / 4)


class OpenAICompatibleClient:
    """Synchronous client for any OpenAI-compatible /chat/completions endpoint."""

    def __init__(
        self,
        role: str,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 30.0,
        transport: Optional[httpx.BaseTransport] = None,
        backoff_s: float = 0.25,
        max_retries: int = 1,
        initial_backoff_s: Optional[float] = None,
        max_backoff_s: float = 8.0,
        cache_enabled: bool = False,
        cache_dir: Optional[Path] = None,
        cache: Optional[ResponseCache] = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0.")
        resolved_backoff = backoff_s if initial_backoff_s is None else initial_backoff_s
        if resolved_backoff < 0.0 or max_backoff_s < 0.0:
            raise ValueError("Backoff delays must be >= 0.0.")

        self.role = role
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.transport = transport
        self.backoff_s = resolved_backoff
        self.max_retries = max_retries
        self.initial_backoff_s = resolved_backoff
        self.max_backoff_s = max_backoff_s

        self.cache_enabled = bool(cache_enabled)
        self._cache: Optional[ResponseCache] = None
        if self.cache_enabled:
            self._cache = cache if cache is not None else ResponseCache(cache_dir=cache_dir)
        self.cache_hits = 0
        self.cache_misses = 0

    def _compute_backoff(self, retry_index: int) -> float:
        """Compute exponential backoff delay capped at max_backoff_s."""
        delay = self.initial_backoff_s * (2**retry_index)
        return min(self.max_backoff_s, delay)

    def _error_response(self, message: str, latency_ms: float = 0.0) -> LLMResponse:
        """Build a normalized error LLMResponse without raising."""
        return LLMResponse(
            text="",
            role=self.role,
            model=self.model,
            input_tokens=0,
            output_tokens=0,
            usage_estimated=False,
            latency_ms=latency_ms,
            cost=0.0,
            error=_sanitize_error(message, self.api_key),
        )

    def _parse_response(
        self,
        data: dict[str, Any],
        prompt_text: str,
        latency_ms: float,
        attempt_count: int = 1,
    ) -> LLMResponse:
        """Extract completion text, token usage, and notional cost from JSON payload."""
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            return self._error_response(
                f"Malformed LLM response after {attempt_count} attempt(s): missing 'choices' list.",
                latency_ms=latency_ms,
            )

        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        if not isinstance(message, dict):
            return self._error_response(
                f"Malformed LLM response after {attempt_count} attempt(s): missing 'choices[0].message'.",
                latency_ms=latency_ms,
            )

        text = message.get("content") or ""
        usage = data.get("usage")
        if (
            isinstance(usage, dict)
            and usage.get("prompt_tokens") is not None
            and usage.get("completion_tokens") is not None
        ):
            input_tokens = int(usage["prompt_tokens"])
            output_tokens = int(usage["completion_tokens"])
            usage_estimated = False
        else:
            input_tokens = _estimate_tokens(prompt_text)
            output_tokens = _estimate_tokens(text)
            usage_estimated = True

        cost = compute_cost(self.role, input_tokens, output_tokens)
        return LLMResponse(
            text=text,
            role=self.role,
            model=self.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usage_estimated=usage_estimated,
            latency_ms=latency_ms,
            cost=cost,
            error=None,
        )

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Send a chat completion request with bounded exponential-backoff retries."""
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        cache_key: Optional[str] = None
        if self.cache_enabled and self._cache is not None:
            cache_key = build_cache_key(
                base_url=self.base_url,
                role=self.role,
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            cached = self._cache.get(cache_key)
            if cached is not None:
                self.cache_hits += 1
                return cached
            self.cache_misses += 1

        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/chat/completions"
        prompt_text = f"{system}\n{prompt}" if system else prompt

        last_error = "Unknown LLM request failure."
        call_start = time.perf_counter()
        total_attempts = 1 + self.max_retries
        # Propagate timeout_s explicitly as the HTTP read timeout so long local
        # generations configured via LLM_TIMEOUT_S wait for the full server reply.
        timeout_config = httpx.Timeout(self.timeout_s, read=self.timeout_s)

        with httpx.Client(timeout=timeout_config, transport=self.transport) as client:
            for attempt in range(total_attempts):
                attempt_count = attempt + 1
                try:
                    response = client.post(url, json=payload, headers=headers)
                except httpx.ReadTimeout as exc:
                    # Catch ReadTimeout before TimeoutException so read timeouts never
                    # retry (retrying a hung generation multiplies wall-clock latency).
                    total_latency_ms = (time.perf_counter() - call_start) * 1000.0
                    last_error = (
                        f"Request read timed out after {attempt_count} attempt(s): {exc}"
                    )
                    return self._error_response(last_error, latency_ms=total_latency_ms)
                except httpx.TimeoutException as exc:
                    # Non-read timeouts (e.g., ConnectTimeout) are transient; retry.
                    last_error = f"Request timed out after {attempt_count} attempt(s): {exc}"
                    if attempt < self.max_retries:
                        time.sleep(self._compute_backoff(attempt))
                        continue
                    total_latency_ms = (time.perf_counter() - call_start) * 1000.0
                    return self._error_response(last_error, latency_ms=total_latency_ms)
                except httpx.TransportError as exc:
                    # Connection and transport failures (e.g., ConnectError) still retry.
                    last_error = f"HTTP transport error after {attempt_count} attempt(s): {exc}"
                    if attempt < self.max_retries:
                        time.sleep(self._compute_backoff(attempt))
                        continue
                    total_latency_ms = (time.perf_counter() - call_start) * 1000.0
                    return self._error_response(last_error, latency_ms=total_latency_ms)
                except httpx.HTTPError as exc:
                    total_latency_ms = (time.perf_counter() - call_start) * 1000.0
                    return self._error_response(
                        f"HTTP error after {attempt_count} attempt(s): {exc}",
                        latency_ms=total_latency_ms,
                    )

                if (
                    response.status_code in _RETRYABLE_STATUS_CODES
                    or 500 <= response.status_code < 600
                ):
                    last_error = (
                        f"LLM endpoint returned HTTP {response.status_code} "
                        f"after {attempt_count} attempt(s)."
                    )
                    if attempt < self.max_retries:
                        time.sleep(self._compute_backoff(attempt))
                        continue
                    total_latency_ms = (time.perf_counter() - call_start) * 1000.0
                    return self._error_response(last_error, latency_ms=total_latency_ms)

                total_latency_ms = (time.perf_counter() - call_start) * 1000.0
                if response.status_code >= 400:
                    return self._error_response(
                        f"LLM endpoint returned HTTP {response.status_code} "
                        f"after {attempt_count} attempt(s).",
                        latency_ms=total_latency_ms,
                    )

                try:
                    data = response.json()
                except ValueError as exc:
                    return self._error_response(
                        f"Invalid JSON from LLM endpoint after {attempt_count} attempt(s): {exc}",
                        latency_ms=total_latency_ms,
                    )

                parsed = self._parse_response(
                    data,
                    prompt_text,
                    total_latency_ms,
                    attempt_count=attempt_count,
                )
                if cache_key is not None and self._cache is not None and parsed.error is None:
                    self._cache.put(cache_key, parsed)
                return parsed

        total_latency_ms = (time.perf_counter() - call_start) * 1000.0
        return self._error_response(last_error, latency_ms=total_latency_ms)
