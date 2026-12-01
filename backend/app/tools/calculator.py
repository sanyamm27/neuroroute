"""Safe AST-based arithmetic evaluator and natural-language expression extractor."""

import ast
import math
import re
from typing import Callable, Optional, Union

from pydantic import BaseModel

_MAX_EXPRESSION_LENGTH = 200
_MAX_AST_NODES = 100
_MAX_POW_BASE = 1e6
_MAX_POW_EXP = 1000
_MAX_RESULT_ABS = 1e100

_ALLOWED_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

# Allowlisted math functions: name -> (callable, min_args, max_args).
_ALLOWED_FUNCTIONS: dict[str, tuple[Callable[..., Union[int, float]], int, int]] = {
    "sqrt": (math.sqrt, 1, 1),
    "abs": (abs, 1, 1),
    "round": (round, 1, 2),
    "floor": (math.floor, 1, 1),
    "ceil": (math.ceil, 1, 1),
}

# A number followed by "%" that is NOT followed by another number or "(" is treated
# as percentage (number/100). "%" between two operands remains modulo (e.g. "10 % 3").
_PERCENT_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?|\.\d+)%(?!\s*(?:[\d.]|\())")

# Extractor patterns for converting natural-language math phrases into expressions.
_SQRT_PHRASE_RE = re.compile(
    r"\bsquare\s+root\s+of\s+(\([^)]+\)|\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_PERCENT_OF_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*%\s+of\s+(\([^)]+\)|\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_MATH_SPAN_RE = re.compile(
    r"(?:(?:\b(?:sqrt|abs|round|floor|ceil)\s*\()|[\(\d]|-\s*\d|(?:\b(?:pi|e)\b))"
    r"(?:\b(?:sqrt|abs|round|floor|ceil|pi|e)\b|\d+(?:\.\d+)?|[+\-*/%^().\s])*",
    re.IGNORECASE,
)
_HAS_OPERATOR_OR_FUNC_RE = re.compile(
    r"(?:\*\*|[+\-*/%^]|\b(?:sqrt|abs|round|floor|ceil)\s*\()",
    re.IGNORECASE,
)
# Guard patterns masked before scanning so dates, seasons, scores, and phone numbers
# are never misclassified as arithmetic subtraction or division.
_SUM_OF_RE = re.compile(
    r"\bsum\s+of\s+(\d+(?:\.\d+)?)\s+and\s+(\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
_PHONE_OR_ID_RE = re.compile(r"\b\d{2,4}(?:-\d{2,4}){2,}\b")
_SLASH_DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_YEAR_RANGE_RE = re.compile(r"\b(?:19|20)\d{2}\s*-\s*(?:\d{2}|(?:19|20)\d{2})\b")
_UNSPACED_DASH_PAIR_RE = re.compile(r"(?<!\()\b\d+-\d+\b(?!\))")
_CALC_INTENT_PREFIX_RE = re.compile(
    r"\b(?:calculate|compute|evaluate|solve)\b|"
    r"\b(?:what\s+is|what's)\s+(?:[\d(]|-\s*\d|sqrt|abs|round|floor|ceil)",
    re.IGNORECASE,
)


class _CalcError(Exception):
    """Internal validation or arithmetic error raised during AST walking."""


class CalcResult(BaseModel):
    """Normalized result returned by evaluate(); errors never raise."""

    expression: str
    value: Optional[Union[int, float]] = None
    formatted: str = ""
    error: Optional[str] = None


def _apply_percent_rule(expr: str) -> str:
    """Convert standalone percentage literals like '15%' into '(15/100)'."""
    return _PERCENT_RE.sub(lambda m: f"({m.group(1)}/100)", expr)


def _format_number(value: Union[int, float]) -> str:
    """Format integers as plain integers and floats with 10 significant digits."""
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return format(float(value), ".10g")


def _eval_binop(
    op_node: ast.operator,
    left: Union[int, float],
    right: Union[int, float],
) -> Union[int, float]:
    """Evaluate a binary arithmetic AST operator with zero and power guards."""
    if isinstance(op_node, ast.Add):
        return left + right
    if isinstance(op_node, ast.Sub):
        return left - right
    if isinstance(op_node, ast.Mult):
        return left * right
    if isinstance(op_node, ast.Div):
        if right == 0:
            raise _CalcError("division by zero")
        return left / right
    if isinstance(op_node, ast.FloorDiv):
        if right == 0:
            raise _CalcError("division by zero")
        return left // right
    if isinstance(op_node, ast.Mod):
        if right == 0:
            raise _CalcError("division by zero")
        return left % right
    if isinstance(op_node, ast.Pow):
        if abs(left) > _MAX_POW_BASE or abs(right) > _MAX_POW_EXP:
            raise _CalcError("exponentiation operand exceeds safety limit")
        try:
            result = left ** right
        except ZeroDivisionError as exc:
            raise _CalcError("division by zero") from exc
        except (OverflowError, ValueError) as exc:
            raise _CalcError(f"arithmetic error: {exc}") from exc
        if isinstance(result, complex):
            raise _CalcError("complex numbers are not supported")
        return result
    raise _CalcError(f"unsupported syntax: {type(op_node).__name__}")


def _eval_node(node: ast.AST) -> Union[int, float]:
    """Recursively evaluate an allowlisted arithmetic AST node."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        # Explicitly check exact type so bool (a subclass of int) is rejected.
        if type(node.value) not in (int, float):
            raise _CalcError(f"unsupported constant type: {type(node.value).__name__}")
        if not math.isfinite(node.value):
            raise _CalcError("non-finite constant is not allowed")
        return node.value

    if isinstance(node, ast.Name):
        if node.id in _ALLOWED_CONSTANTS:
            return _ALLOWED_CONSTANTS[node.id]
        raise _CalcError(f"unsupported name: {node.id}")

    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise _CalcError(f"unsupported syntax: {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        return _eval_binop(node.op, left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise _CalcError(f"unsupported syntax: {type(node.func).__name__}")
        func_name = node.func.id
        if func_name not in _ALLOWED_FUNCTIONS:
            raise _CalcError(f"unsupported function: {func_name}")
        if node.keywords:
            raise _CalcError("keyword arguments are not allowed")
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                raise _CalcError("starred arguments are not allowed")

        func, min_args, max_args = _ALLOWED_FUNCTIONS[func_name]
        if not (min_args <= len(node.args) <= max_args):
            raise _CalcError(
                f"invalid argument count for {func_name}: expected {min_args}..{max_args}"
            )
        eval_args = [_eval_node(arg) for arg in node.args]
        if func_name == "round" and len(eval_args) == 2:
            if type(eval_args[1]) is not int:
                raise _CalcError("round precision must be an integer")
        try:
            result = func(*eval_args)
        except (ValueError, TypeError, OverflowError) as exc:
            raise _CalcError(f"math error in {func_name}: {exc}") from exc
        return result

    raise _CalcError(f"unsupported syntax: {type(node).__name__}")


def evaluate(expression: str) -> CalcResult:
    """Safely parse and evaluate an arithmetic expression without eval/exec/compile."""
    if not isinstance(expression, str):
        return CalcResult(expression="", error="expression must be a string")

    normalized = " ".join(expression.strip().split())
    if not normalized:
        return CalcResult(expression="", error="empty expression")
    if len(normalized) > _MAX_EXPRESSION_LENGTH:
        return CalcResult(
            expression=normalized,
            error=f"expression exceeds maximum length of {_MAX_EXPRESSION_LENGTH}",
        )

    prepared = _apply_percent_rule(normalized)

    try:
        tree = ast.parse(prepared, mode="eval")
    except SyntaxError as exc:
        return CalcResult(expression=normalized, error=f"syntax error: {exc.msg}")

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > _MAX_AST_NODES:
        return CalcResult(
            expression=normalized,
            error=f"expression exceeds maximum AST node count of {_MAX_AST_NODES}",
        )

    try:
        value = _eval_node(tree)
    except _CalcError as exc:
        return CalcResult(expression=normalized, error=str(exc))

    if isinstance(value, complex) or not math.isfinite(value):
        return CalcResult(expression=normalized, error="result is not a finite real number")

    if abs(value) > _MAX_RESULT_ABS:
        return CalcResult(
            expression=normalized,
            error="result exceeds maximum magnitude of 1e100",
        )

    return CalcResult(
        expression=normalized,
        value=value,
        formatted=_format_number(value),
        error=None,
    )


def extract_expression(text: str) -> Optional[str]:
    """Extract a single arithmetic expression from natural language using regex rules.

    Limitations:
    - Handles single-step or parenthesized numeric formulas and common English operator
      phrases ('plus', 'minus', 'times', 'multiplied by', 'divided by', 'over',
      'to the power of', 'X% of Y', 'square root of N').
    - Does not parse written-out number words (e.g. 'twelve') or multi-sentence word
      problems; an LLM-assisted extractor can complement this in a later task.
    """
    if not text or not text.strip():
        return None

    normalized = text.strip()
    # Mask phone/ID numbers, slash dates, and year/season ranges before scanning.
    normalized = _PHONE_OR_ID_RE.sub(" ", normalized)
    normalized = _SLASH_DATE_RE.sub(" ", normalized)
    normalized = _YEAR_RANGE_RE.sub(" ", normalized)
    if not _CALC_INTENT_PREFIX_RE.search(normalized):
        normalized = _UNSPACED_DASH_PAIR_RE.sub(" ", normalized)

    normalized = _SUM_OF_RE.sub(r"\1 + \2", normalized)
    normalized = _SQRT_PHRASE_RE.sub(r"sqrt(\1)", normalized)
    normalized = _PERCENT_OF_RE.sub(r"(\1/100)*\2", normalized)

    replacements = (
        (r"\bto\s+the\s+power\s+of\b", " ** "),
        (r"\bmultiplied\s+by\b", " * "),
        (r"\bdivided\s+by\b", " / "),
        (r"\bplus\b", " + "),
        (r"\bminus\b", " - "),
        (r"\btimes\b", " * "),
        (r"(?<=[\d\)])\s+\bover\b\s+(?=[\d\(])", " / "),
        (r"÷", " / "),
        (r"\^", " ** "),
        (r"(?<=[\d\)])\s*[x×]\s*(?=[\d\(])", " * "),
    )
    for pattern, repl in replacements:
        normalized = re.sub(pattern, repl, normalized, flags=re.IGNORECASE)

    for match in _MATH_SPAN_RE.finditer(normalized):
        candidate = " ".join(match.group(0).strip().rstrip(".").split())
        if not candidate:
            continue
        if not _HAS_OPERATOR_OR_FUNC_RE.search(candidate):
            continue
        if not re.search(r"\d|\bpi\b|\be\b", candidate):
            continue
        return candidate

    return None
