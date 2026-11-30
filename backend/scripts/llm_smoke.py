"""Manual smoke-test script for checking configured LLM roles."""

from pathlib import Path
import sys

# Ensure `backend/` is importable when running from repository root.
_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.config import load_settings  # noqa: E402
from app.llm.factory import SUPPORTED_ROLES, get_client  # noqa: E402


def main() -> None:
    """Ping each configured LLM role with a minimal prompt and log telemetry."""
    cfg = load_settings()
    prompt = "Reply with the single word OK."

    for role in SUPPORTED_ROLES:
        try:
            client = get_client(role, cfg=cfg)
        except ValueError as exc:
            print(f"role={role} status=unconfigured error={exc}")
            continue

        resp = client.generate(prompt)
        print(
            f"role={resp.role} model={resp.model} "
            f"latency_ms={resp.latency_ms:.2f} "
            f"input_tokens={resp.input_tokens} output_tokens={resp.output_tokens} "
            f"usage_estimated={resp.usage_estimated} cost={resp.cost:.8f} "
            f"error={resp.error}"
        )


if __name__ == "__main__":
    main()
