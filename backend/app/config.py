"""Application configuration loaded from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel

# Load variables from the repository-level .env file if present.
_ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(_ROOT_DIR / ".env")


def _resolve_db_path(raw_path: str) -> Path:
    """Resolve a configured database path relative to the repository root."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return _ROOT_DIR / candidate


class Settings(BaseModel):
    """Runtime settings for the NeuroRoute backend."""

    app_env: str = os.getenv("APP_ENV", "development")
    app_host: str = os.getenv("APP_HOST", "0.0.0.0")
    app_port: int = int(os.getenv("APP_PORT", "8000"))
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    db_path: Path = _resolve_db_path(os.getenv("DB_PATH", "data/neuroroute.db"))
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./data/neuroroute.db")


settings = Settings()
