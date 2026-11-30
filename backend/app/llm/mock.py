"""Deterministic mock LLM client for offline tests and local development."""

from typing import Optional

from app.llm.base import LLMResponse
from app.llm.pricing import compute_cost


class MockLLMClient:
    """Offline deterministic LLM client returning canned responses without network I/O."""

    def __init__(
        self,
        role: str,
        canned_text: str = "mock answer",
        simulated_latency_ms: float = 1.0,
    ) -> None:
        self.role = role
        self.canned_text = canned_text
        self.simulated_latency_ms = float(simulated_latency_ms)
        self.model = f"mock-{role}"
        self.last_prompt: Optional[str] = None
        self.last_system: Optional[str] = None

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Return a deterministic mock response with word-count token estimates."""
        _ = (max_tokens, temperature)
        self.last_prompt = prompt
        self.last_system = system
        prompt_text = f"{system}\n{prompt}" if system else prompt
        input_tokens = len(prompt_text.split())
        output_tokens = len(self.canned_text.split())
        cost = compute_cost(self.role, input_tokens, output_tokens)

        return LLMResponse(
            text=self.canned_text,
            role=self.role,
            model=self.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            usage_estimated=True,
            latency_ms=self.simulated_latency_ms,
            cost=cost,
            error=None,
        )
