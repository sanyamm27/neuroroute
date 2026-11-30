"""Factory for constructing configured or mock LLM clients by role."""

from typing import Optional

from app.config import Settings, settings
from app.llm.base import LLMClient
from app.llm.mock import MockLLMClient
from app.llm.openai_compatible import OpenAICompatibleClient

SUPPORTED_ROLES = ("small", "medium", "large", "verifier")


def _role_fields(cfg: Settings, role: str) -> tuple[str, str, str]:
    """Return (base_url, api_key, model) configured for a given role."""
    mapping = {
        "small": (cfg.llm_small_base_url, cfg.llm_small_api_key, cfg.llm_small_model),
        "medium": (cfg.llm_medium_base_url, cfg.llm_medium_api_key, cfg.llm_medium_model),
        "large": (cfg.llm_large_base_url, cfg.llm_large_api_key, cfg.llm_large_model),
        "verifier": (
            cfg.llm_verifier_base_url,
            cfg.llm_verifier_api_key,
            cfg.llm_verifier_model,
        ),
    }
    return mapping[role]


def get_client(role: str, cfg: Optional[Settings] = None) -> LLMClient:
    """Return an LLMClient for the requested role based on runtime settings."""
    if role not in SUPPORTED_ROLES:
        supported = ", ".join(SUPPORTED_ROLES)
        raise ValueError(f"Unsupported LLM role {role!r}. Expected one of: {supported}.")

    active = cfg if cfg is not None else settings
    if active.llm_mock:
        return MockLLMClient(role=role)

    base_url, api_key, model = _role_fields(active, role)
    prefix = f"LLM_{role.upper()}"
    missing = [
        env_name
        for env_name, value in (
            (f"{prefix}_BASE_URL", base_url),
            (f"{prefix}_API_KEY", api_key),
            (f"{prefix}_MODEL", model),
        )
        if not value.strip()
    ]
    if missing:
        raise ValueError(
            f"LLM role {role!r} is not configured (LLM_MOCK is false). "
            f"Missing environment variable(s): {', '.join(missing)}."
        )

    return OpenAICompatibleClient(
        role=role,
        base_url=base_url,
        api_key=api_key,
        model=model,
        timeout_s=active.llm_timeout_s,
    )
