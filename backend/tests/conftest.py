"""Shared pytest fixtures keeping offline tests isolated from local .env overrides."""

import pytest

from app.config import settings


@pytest.fixture(autouse=True)
def _default_mock_mode_for_offline_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default LLM_MOCK to true so offline unit tests ignore developer .env live settings.

    Tests exercising live/non-mock settings override LLM_MOCK via monkeypatch.setenv
    and construct a fresh Settings via load_settings().
    """
    monkeypatch.setenv("LLM_MOCK", "true")
    monkeypatch.setattr(settings, "llm_mock", True)
