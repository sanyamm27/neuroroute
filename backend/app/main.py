"""FastAPI entrypoint for the NeuroRoute adaptive inference backend."""

from fastapi import FastAPI

from app.config import settings

app = FastAPI(
    title="NeuroRoute",
    description="Adaptive AI inference architecture API.",
    version="0.1.0",
)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service health status."""
    _ = settings.app_env
    return {"status": "ok"}
