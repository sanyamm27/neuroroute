"""Demo script printing safe calculator evaluate() results on sample expressions."""

from pathlib import Path
import sys

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.tools.calculator import evaluate  # noqa: E402

EXPRESSIONS = [
    "2 + 3 * 4",
    "(12 + 8) / 4",
    "15%",
    "15% * 200",
    "10 % 3",
    "sqrt(144) + round(pi, 2)",
    "10 / 0",
    "__import__('os').system('echo x')",
    "lambda x: x",
    "9**9**9",
]


def main() -> None:
    """Evaluate sample safe and unsafe expressions and print CalcResult lines."""
    for expr in EXPRESSIONS:
        res = evaluate(expr)
        print(
            f"expr={res.expression!r} -> formatted={res.formatted!r} "
            f"value={res.value!r} error={res.error!r}"
        )


if __name__ == "__main__":
    main()
