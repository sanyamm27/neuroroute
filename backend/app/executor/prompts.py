"""Prompt constants and formatting helpers for plan execution."""

from typing import Any

DEFAULT_SYSTEM_PROMPT = "Answer accurately and concisely."

RAG_SYSTEM = (
    "Answer the question using the provided context. "
    "If the context does not contain the answer, say you cannot find it in the provided context. "
    "Be concise."
)

RAG_PROMPT = "Context:\n{context}\n\nQuestion: {question}"


def format_rag_context(passages: list[dict[str, Any]]) -> str:
    """Format retrieved passage dicts as numbered '[i] title: text' blocks."""
    blocks = [
        f"[{idx}] {item['title']}: {item['text']}"
        for idx, item in enumerate(passages, start=1)
    ]
    return "\n\n".join(blocks)


def build_rag_prompt(question: str, passages: list[dict[str, Any]]) -> str:
    """Build the RAG user prompt from retrieved passages and the original question."""
    context = format_rag_context(passages)
    return RAG_PROMPT.format(context=context, question=question)
