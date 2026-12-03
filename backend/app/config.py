"""Application configuration loaded from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

# Load variables from the repository-level .env file if present.
_ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(_ROOT_DIR / ".env")


def _resolve_repo_path(raw_path: str) -> Path:
    """Resolve a configured path relative to the repository root."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return _ROOT_DIR / candidate


def _parse_bool(raw_value: str) -> bool:
    """Parse common boolean strings from environment variables."""
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    """Runtime settings for the NeuroRoute backend."""

    app_env: str
    app_host: str
    app_port: int
    log_level: str
    db_path: Path

    embedding_model: str
    corpus_path: Path
    index_dir: Path
    retrieval_top_k: int
    warmup_retriever: bool

    default_max_tokens: int
    default_max_latency_ms: int
    default_max_cost: float

    llm_mock: bool
    llm_timeout_s: float
    llm_max_retries: int
    llm_initial_backoff_s: float
    llm_max_backoff_s: float
    llm_cache_enabled: bool
    llm_cache_dir: Path
    auto_verify: bool
    escalation_enabled: bool
    max_escalations: int
    strict_cost_budget: bool

    llm_small_base_url: str
    llm_small_api_key: str
    llm_small_model: str

    llm_medium_base_url: str
    llm_medium_api_key: str
    llm_medium_model: str

    llm_large_base_url: str
    llm_large_api_key: str
    llm_large_model: str

    llm_verifier_base_url: str
    llm_verifier_api_key: str
    llm_verifier_model: str


def load_settings() -> Settings:
    """Load current environment variables into a Settings instance."""
    return Settings(
        app_env=os.getenv("APP_ENV", "development"),
        app_host=os.getenv("APP_HOST", "0.0.0.0"),
        app_port=int(os.getenv("APP_PORT", "8000")),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        db_path=_resolve_repo_path(os.getenv("DB_PATH", "data/neuroroute.db")),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        corpus_path=_resolve_repo_path(os.getenv("CORPUS_PATH", "data/corpus.jsonl")),
        index_dir=_resolve_repo_path(os.getenv("INDEX_DIR", "data/index")),
        retrieval_top_k=int(os.getenv("RETRIEVAL_TOP_K", "3")),
        warmup_retriever=_parse_bool(os.getenv("WARMUP_RETRIEVER", "true")),
        default_max_tokens=int(os.getenv("DEFAULT_MAX_TOKENS", "1024")),
        default_max_latency_ms=int(os.getenv("DEFAULT_MAX_LATENCY_MS", "10000")),
        default_max_cost=float(os.getenv("DEFAULT_MAX_COST", "0.10")),
        llm_mock=_parse_bool(os.getenv("LLM_MOCK", "true")),
        llm_timeout_s=float(os.getenv("LLM_TIMEOUT_S", "30")),
        llm_max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")),
        llm_initial_backoff_s=float(os.getenv("LLM_INITIAL_BACKOFF_S", "0.5")),
        llm_max_backoff_s=float(os.getenv("LLM_MAX_BACKOFF_S", "8.0")),
        llm_cache_enabled=_parse_bool(os.getenv("LLM_CACHE_ENABLED", "false")),
        llm_cache_dir=_resolve_repo_path(os.getenv("LLM_CACHE_DIR", "data/llm_cache")),
        auto_verify=_parse_bool(os.getenv("AUTO_VERIFY", "false")),
        escalation_enabled=_parse_bool(os.getenv("ESCALATION_ENABLED", "true")),
        max_escalations=int(os.getenv("MAX_ESCALATIONS", "2")),
        strict_cost_budget=_parse_bool(os.getenv("STRICT_COST_BUDGET", "false")),
        llm_small_base_url=os.getenv("LLM_SMALL_BASE_URL", ""),
        llm_small_api_key=os.getenv("LLM_SMALL_API_KEY", ""),
        llm_small_model=os.getenv("LLM_SMALL_MODEL", ""),
        llm_medium_base_url=os.getenv("LLM_MEDIUM_BASE_URL", ""),
        llm_medium_api_key=os.getenv("LLM_MEDIUM_API_KEY", ""),
        llm_medium_model=os.getenv("LLM_MEDIUM_MODEL", ""),
        llm_large_base_url=os.getenv("LLM_LARGE_BASE_URL", ""),
        llm_large_api_key=os.getenv("LLM_LARGE_API_KEY", ""),
        llm_large_model=os.getenv("LLM_LARGE_MODEL", ""),
        llm_verifier_base_url=os.getenv("LLM_VERIFIER_BASE_URL", ""),
        llm_verifier_api_key=os.getenv("LLM_VERIFIER_API_KEY", ""),
        llm_verifier_model=os.getenv("LLM_VERIFIER_MODEL", ""),
    )


settings = load_settings()
