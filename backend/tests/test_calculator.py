"""Offline tests for safe calculator, tool steps, grounded prompts, and warm-up."""

import logging
import math
from pathlib import Path
import time

from fastapi.testclient import TestClient
import pytest

from app.config import settings
from app.executor.prompts import (
    RAG_PROMPT,
    RAG_SYSTEM,
    RAG_WITH_TOOL_SYSTEM,
    TOOL_SYSTEM,
    build_grounded_prompt,
    build_rag_prompt,
)
from app.executor.runner import run_plan
from app.llm.mock import MockLLMClient
from app.main import app
from app.retrieval.embedder import HashingEmbedder
from app.retrieval.index import DenseIndex
from app.retrieval.service import _CACHE, retrieve
from app.schemas import Budget, Plan, Query, Step
from app.tools.calculator import evaluate, extract_expression


def test_valid_arithmetic_operations() -> None:
    """Basic precedence, parentheses, power, floor div, modulo, and unary minus work."""
    assert evaluate("2 + 3 * 4").formatted == "14"
    assert evaluate("(2 + 3) * 4").formatted == "20"
    assert evaluate("2 ** 10").formatted == "1024"
    assert evaluate("17 // 5").formatted == "3"
    assert evaluate("10 % 3").formatted == "1"
    assert evaluate("-7 + 2").formatted == "-5"


def test_percent_rule_and_modulo_distinction() -> None:
    """Percent literals convert to /100 while binary % remains modulo."""
    r1 = evaluate("15%")
    assert r1.error is None
    assert r1.value == pytest.approx(0.15)
    assert r1.formatted == "0.15"

    r2 = evaluate("15% * 200")
    assert r2.error is None
    assert r2.value == pytest.approx(30.0)
    assert r2.formatted == "30"

    r3 = evaluate("10 % (2 + 1)")
    assert r3.error is None
    assert r3.value == 1


def test_allowed_functions_and_constants() -> None:
    """Allowlisted math functions and constants pi, e evaluate accurately."""
    assert evaluate("sqrt(144)").formatted == "12"
    assert evaluate("abs(-42)").formatted == "42"
    assert evaluate("round(3.14159, 2)").formatted == "3.14"
    assert evaluate("floor(3.9)").formatted == "3"
    assert evaluate("ceil(3.1)").formatted == "4"
    assert evaluate("pi").value == pytest.approx(math.pi)
    assert evaluate("e").value == pytest.approx(math.e)


def test_division_by_zero_and_syntax_errors() -> None:
    """Division/modulo by zero and syntax errors return error text without raising."""
    div_zero = evaluate("10 / 0")
    assert div_zero.value is None
    assert div_zero.error == "division by zero"

    mod_zero = evaluate("10 % 0")
    assert mod_zero.error == "division by zero"

    bad_syntax = evaluate("2 + * 3")
    assert bad_syntax.value is None
    assert bad_syntax.error is not None
    assert "syntax error" in bad_syntax.error


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('echo x')",
        "().__class__",
        "open('f')",
        "lambda x: x",
        "[1, 2, 3]",
        "'a' * 5",
        "1 if 1 else 2",
        "1 < 2",
        "x",
        "round(3.14, ndigits=1)",
    ],
)
def test_unsafe_inputs_are_rejected(expr: str) -> None:
    """All disallowed AST constructs, names, and kwargs are rejected safely."""
    res = evaluate(expr)
    assert res.value is None
    assert res.error is not None


def test_safety_limits_reject_fast() -> None:
    """9**9**9, >200-char expressions, and >1e100 results fail well under 1s."""
    t0 = time.perf_counter()
    r_tower = evaluate("9**9**9")
    r_long = evaluate("1+" * 150 + "1")
    r_huge = evaluate("1e60 * 1e60")
    elapsed = time.perf_counter() - t0

    assert elapsed < 1.0
    assert r_tower.error is not None
    assert r_long.error is not None
    assert r_huge.error is not None


def test_bool_and_string_constants_rejected() -> None:
    """Boolean and string literals are rejected even though bool subclasses int."""
    r_bool = evaluate("True + 1")
    r_str = evaluate('"hello"')

    assert r_bool.value is None
    assert r_bool.error is not None
    assert r_str.value is None
    assert r_str.error is not None


def test_extract_expression_cases() -> None:
    """extract_expression parses common math phrases and returns None on non-math text."""
    e1 = extract_expression("What is 15% of 240?")
    assert e1 is not None
    assert evaluate(e1).formatted == "36"

    e2 = extract_expression("what is 12 plus 30")
    assert e2 is not None
    assert evaluate(e2).formatted == "42"

    e3 = extract_expression("calculate (3+4)*5")
    assert e3 is not None
    assert evaluate(e3).formatted == "35"

    e4 = extract_expression("square root of 144")
    assert e4 is not None
    assert evaluate(e4).formatted == "12"

    assert extract_expression("who wrote Hamlet") is None
    assert extract_expression("Who won in the 2015-16 season?") is None
    assert extract_expression("What was the final score, 24-10, in Super Bowl 50?") is None
    assert extract_expression("Between 1990-1995 which team won most titles?") is None
    assert extract_expression("When was the treaty signed, February 7, 2016?") is None
    assert extract_expression("On 7/2/2016 what happened?") is None
    assert extract_expression("Call 555-123-4567 for details") is None


def test_tool_step_in_run_plan_success_and_errors() -> None:
    """Tool steps format '<expr> = <val>' with zero cost/tokens and record errors cleanly."""
    q_ok = Query(text="What is 15% of 240?")
    plan_ok = Plan(
        query_id=q_ok.query_id,
        steps=[Step(step_id="t1", type="tool", component="calculator", depends_on=[])],
        budget=Budget(max_tokens=256, max_latency_ms=1000, max_cost=0.05),
        router_name="tool_test",
    )
    res_ok = run_plan(plan_ok, q_ok)
    assert len(res_ok) == 1
    assert res_ok[0].error is None
    assert res_ok[0].output == "(15/100)*240 = 36"
    assert res_ok[0].input_tokens == 0
    assert res_ok[0].output_tokens == 0
    assert res_ok[0].cost == 0.0
    assert res_ok[0].latency_ms >= 0.0

    q_missing = Query(text="Who wrote Hamlet?")
    plan_missing = Plan(
        query_id=q_missing.query_id,
        steps=[Step(step_id="t1", type="tool", component="calculator", depends_on=[])],
        budget=Budget(max_tokens=256, max_latency_ms=1000, max_cost=0.05),
        router_name="tool_test",
    )
    res_missing = run_plan(plan_missing, q_missing)
    assert res_missing[0].output == ""
    assert res_missing[0].error == "no expression found"

    plan_bad = Plan(
        query_id=q_missing.query_id,
        steps=[
            Step(
                step_id="t1",
                type="tool",
                component="calculator",
                depends_on=[],
                params={"expression": "10 / 0"},
            )
        ],
        budget=Budget(max_tokens=256, max_latency_ms=1000, max_cost=0.05),
        router_name="tool_test",
    )
    res_bad = run_plan(plan_bad, q_missing)
    assert res_bad[0].output == ""
    assert res_bad[0].error == "division by zero"

    plan_unknown = Plan(
        query_id=q_missing.query_id,
        steps=[Step(step_id="t1", type="tool", component="python_exec", depends_on=[])],
        budget=Budget(max_tokens=256, max_latency_ms=1000, max_cost=0.05),
        router_name="tool_test",
    )
    res_unknown = run_plan(plan_unknown, q_missing)
    assert res_unknown[0].error is not None


def test_generate_with_tool_and_combined_retrieve_plus_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Generate receives TOOL_SYSTEM for tool-only and combined blocks for retrieve+tool."""
    mock_small = MockLLMClient(role="small")
    monkeypatch.setattr("app.executor.runner.get_client", lambda role, cfg=None: mock_small)

    # 1) Tool only
    q_tool = Query(text="What is 12 plus 30?")
    plan_tool = Plan(
        query_id=q_tool.query_id,
        steps=[
            Step(step_id="s1", type="tool", component="calculator", depends_on=[]),
            Step(step_id="s2", type="generate", component="small_llm", depends_on=["s1"]),
        ],
        budget=Budget(max_tokens=256, max_latency_ms=1000, max_cost=0.05),
        router_name="tool_gen",
    )
    res_tool = run_plan(plan_tool, q_tool)
    assert len(res_tool) == 2
    assert res_tool[1].error is None
    assert mock_small.last_system == TOOL_SYSTEM
    assert mock_small.last_prompt is not None
    assert "Tool result:\n12 + 30 = 42" in mock_small.last_prompt
    assert "Question: What is 12 plus 30?" in mock_small.last_prompt

    # 2) Both retrieve and tool
    docs = [
        {
            "passage_id": "p000000",
            "title": "Tax Rate",
            "text": "The applicable sales tax rate is 15 percent.",
        }
    ]
    embedder = HashingEmbedder(dim=128)
    index = DenseIndex.build(docs, embedder)

    def offline_retriever(query_text: str, top_k: int = 3, cfg=None):
        return retrieve(
            query_text,
            top_k=top_k,
            cfg=cfg,
            embedder=embedder,
            index=index,
            passages=docs,
        )

    q_both = Query(text="What is 15% of 200 based on the tax rule?")
    plan_both = Plan(
        query_id=q_both.query_id,
        steps=[
            Step(step_id="s1", type="retrieve", component="retriever", depends_on=[], params={"top_k": 1}),
            Step(
                step_id="s2",
                type="tool",
                component="calculator",
                depends_on=[],
                params={"expression": "15% * 200"},
            ),
            Step(
                step_id="s3",
                type="generate",
                component="small_llm",
                depends_on=["s1", "s2"],
            ),
        ],
        budget=Budget(max_tokens=256, max_latency_ms=1000, max_cost=0.05),
        router_name="rag_tool",
    )
    res_both = run_plan(plan_both, q_both, retriever=offline_retriever)
    assert len(res_both) == 3
    assert res_both[2].error is None
    assert mock_small.last_system == RAG_WITH_TOOL_SYSTEM
    assert mock_small.last_prompt is not None
    assert "Context:\n[1] Tax Rate:" in mock_small.last_prompt
    assert "Tool result:\n15% * 200 = 30" in mock_small.last_prompt


def test_failing_tool_step_skips_dependent_generate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing tool step causes dependent generate to skip with dependency error."""
    mock_small = MockLLMClient(role="small")
    monkeypatch.setattr("app.executor.runner.get_client", lambda role, cfg=None: mock_small)

    query = Query(text="No math here")
    plan = Plan(
        query_id=query.query_id,
        steps=[
            Step(step_id="step-tool", type="tool", component="calculator", depends_on=[]),
            Step(
                step_id="step-gen",
                type="generate",
                component="small_llm",
                depends_on=["step-tool"],
            ),
        ],
        budget=Budget(max_tokens=256, max_latency_ms=1000, max_cost=0.05),
        router_name="fail_tool",
    )

    results = run_plan(plan, query)
    assert results[0].error == "no expression found"
    assert results[1].output == ""
    assert results[1].error == "dependency step-tool failed"
    assert mock_small.last_prompt is None


def test_existing_rag_prompt_unchanged() -> None:
    """build_rag_prompt and build_grounded_prompt preserve Task 6 RAG formatting."""
    passages = [{"passage_id": "p0", "title": "Title", "text": "Body text."}]
    expected_prompt = RAG_PROMPT.format(context="[1] Title: Body text.", question="Why?")

    assert build_rag_prompt("Why?", passages) == expected_prompt
    sys_prompt, usr_prompt = build_grounded_prompt("Why?", passages=passages)
    assert sys_prompt == RAG_SYSTEM
    assert usr_prompt == expected_prompt


def test_retriever_warmup_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """App starts with warning when index is missing and skips warm-up when disabled."""
    _CACHE.clear()
    monkeypatch.setattr(settings, "db_path", tmp_path / "warmup.db")
    monkeypatch.setattr(settings, "corpus_path", tmp_path / "missing_corpus.jsonl")
    monkeypatch.setattr(settings, "index_dir", tmp_path / "missing_index")

    # 1) Warm-up enabled with missing index -> logs warning, app starts cleanly.
    monkeypatch.setattr(settings, "warmup_retriever", True)
    with caplog.at_level(logging.WARNING):
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
    assert any("Retriever warm-up skipped" in rec.message for rec in caplog.records)

    # 2) Warm-up disabled -> retrieve is never called at startup.
    called = {"count": 0}

    def spy_retrieve(*args, **kwargs):
        _ = (args, kwargs)
        called["count"] += 1

    monkeypatch.setattr("app.main.retrieve", spy_retrieve)
    monkeypatch.setattr(settings, "warmup_retriever", False)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
    assert called["count"] == 0
