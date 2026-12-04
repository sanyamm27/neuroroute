"""Prompt constants and formatting helpers for grounded plan execution."""

from typing import Any, Optional

DEFAULT_SYSTEM_PROMPT = "Answer accurately and concisely."

RAG_SYSTEM = (
    "Answer the question using the provided context. "
    "If the context does not contain the answer, say you cannot find it in the provided context. "
    "Be concise."
)

RAG_SOFT_SYSTEM = (
    "Use the context if it is relevant to the question. "
    "If it is not relevant or does not contain the answer, ignore it and answer from your own knowledge. "
    "Be concise."
)

TOOL_SYSTEM = (
    "A calculator tool computed an exact result. "
    "Use it to answer the question, and state the final answer clearly. "
    "Be concise."
)

RAG_WITH_TOOL_SYSTEM = (
    f"{RAG_SYSTEM} Exact tool results are provided and take priority over other text."
)

RAG_SOFT_WITH_TOOL_SYSTEM = (
    f"{RAG_SOFT_SYSTEM} Exact tool results are provided and take priority over other text."
)

RAG_PROMPT = "Context:\n{context}\n\nQuestion: {question}"
RAG_SOFT_PROMPT = "Reference context (use if relevant):\n{context}\n\nQuestion: {question}"
TOOL_PROMPT = "Tool result:\n{tool_results}\n\nQuestion: {question}"
RAG_WITH_TOOL_PROMPT = (
    "Context:\n{context}\n\nTool result:\n{tool_results}\n\nQuestion: {question}"
)
RAG_SOFT_WITH_TOOL_PROMPT = (
    "Reference context (use if relevant):\n{context}\n\nTool result:\n{tool_results}\n\nQuestion: {question}"
)


def format_rag_context(passages: list[dict[str, Any]]) -> str:
    """Format retrieved passage dicts as numbered '[i] title: text' blocks."""
    blocks = [
        f"[{idx}] {item['title']}: {item['text']}"
        for idx, item in enumerate(passages, start=1)
    ]
    return "\n\n".join(blocks)


def build_grounded_prompt(
    question: str,
    passages: Optional[list[dict[str, Any]]] = None,
    tool_results: Optional[list[str]] = None,
    grounding: str = "strict",
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for retrieved context, tool outputs, or both."""
    if grounding not in {"strict", "soft"}:
        raise ValueError(f"Unsupported grounding mode {grounding!r}; expected 'strict' or 'soft'.")

    has_passages = passages is not None
    has_tools = bool(tool_results)
    is_soft = grounding == "soft"

    if has_passages and has_tools:
        context = format_rag_context(passages or [])
        tools_block = "\n".join(tool_results or [])
        sys_prompt = RAG_SOFT_WITH_TOOL_SYSTEM if is_soft else RAG_WITH_TOOL_SYSTEM
        usr_tmpl = RAG_SOFT_WITH_TOOL_PROMPT if is_soft else RAG_WITH_TOOL_PROMPT
        return (
            sys_prompt,
            usr_tmpl.format(
                context=context, tool_results=tools_block, question=question
            ),
        )

    if has_passages:
        context = format_rag_context(passages or [])
        sys_prompt = RAG_SOFT_SYSTEM if is_soft else RAG_SYSTEM
        usr_tmpl = RAG_SOFT_PROMPT if is_soft else RAG_PROMPT
        return sys_prompt, usr_tmpl.format(context=context, question=question)

    if has_tools:
        tools_block = "\n".join(tool_results or [])
        return TOOL_SYSTEM, TOOL_PROMPT.format(
            tool_results=tools_block, question=question
        )

    return DEFAULT_SYSTEM_PROMPT, question


def build_rag_prompt(question: str, passages: list[dict[str, Any]]) -> str:
    """Build the RAG user prompt from retrieved passages and the original question."""
    _, prompt = build_grounded_prompt(question, passages=passages)
    return prompt
