"""Shared response contract and client protocol for LLM providers."""

from typing import Optional, Protocol, runtime_checkable

from pydantic import BaseModel, Field


class LLMResponse(BaseModel):
    """Normalized response returned by any LLM client implementation."""

    text: str
    role: str
    model: str
    input_tokens: int = Field(..., ge=0)
    output_tokens: int = Field(..., ge=0)
    usage_estimated: bool
    latency_ms: float = Field(..., ge=0.0)
    cost: float = Field(..., ge=0.0)
    error: Optional[str] = None


@runtime_checkable
class LLMClient(Protocol):
    """Provider-agnostic interface for text generation."""

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Generate a completion for the given prompt and return an LLMResponse."""
        ...
