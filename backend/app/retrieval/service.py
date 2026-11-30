"""Process-cached retrieval service returning ranked passages and latency."""

import json
from pathlib import Path
import time
from typing import Optional

from app.config import Settings, settings
from app.retrieval.embedder import Embedder, SentenceTransformerEmbedder
from app.retrieval.index import DenseIndex
from app.schemas import RetrievalResult, RetrievedPassage

# Process-level cache keyed by (corpus_path, index_dir, embedding_model).
_CACHE: dict[
    tuple[Path, Path, str],
    tuple[list[dict[str, str]], DenseIndex, Embedder],
] = {}


def load_corpus(corpus_path: Path) -> list[dict[str, str]]:
    """Load passage records from a JSONL corpus file."""
    passages: list[dict[str, str]] = []
    with corpus_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                passages.append(json.loads(stripped))
    return passages


def _get_cached_resources(
    cfg: Settings,
) -> tuple[list[dict[str, str]], DenseIndex, Embedder]:
    """Lazily load and cache corpus, DenseIndex, and SentenceTransformerEmbedder."""
    cache_key = (cfg.corpus_path, cfg.index_dir, cfg.embedding_model)
    if cache_key in _CACHE:
        return _CACHE[cache_key]

    emb_file = cfg.index_dir / "embeddings.npy"
    meta_file = cfg.index_dir / "meta.json"
    if not cfg.corpus_path.exists() or not emb_file.exists() or not meta_file.exists():
        raise FileNotFoundError(
            "Retrieval corpus or index files are missing. "
            "Run 'python backend/scripts/download_squad.py' and "
            "'python backend/scripts/build_corpus_index.py' first."
        )

    passages = load_corpus(cfg.corpus_path)
    index = DenseIndex.load(cfg.index_dir)
    embedder = SentenceTransformerEmbedder(model_name=cfg.embedding_model)
    _CACHE[cache_key] = (passages, index, embedder)
    return passages, index, embedder


def retrieve(
    query_text: str,
    top_k: int = 3,
    cfg: Optional[Settings] = None,
    embedder: Optional[Embedder] = None,
    index: Optional[DenseIndex] = None,
    passages: Optional[list[dict[str, str]]] = None,
) -> RetrievalResult:
    """Retrieve top_k matching passages for query_text and measure latency."""
    active = cfg if cfg is not None else settings
    k = top_k if top_k is not None else active.retrieval_top_k

    if embedder is not None and index is not None:
        if passages is None:
            if not active.corpus_path.exists():
                raise FileNotFoundError(
                    "Retrieval corpus file is missing. "
                    "Run 'python backend/scripts/download_squad.py' and "
                    "'python backend/scripts/build_corpus_index.py' first."
                )
            loaded_passages = load_corpus(active.corpus_path)
        else:
            loaded_passages = passages
        active_embedder = embedder
        active_index = index
    else:
        loaded_passages, active_index, active_embedder = _get_cached_resources(active)

    start = time.perf_counter()
    if not query_text.strip() or k <= 0:
        ranked: list[tuple[int, float]] = []
    else:
        query_vec = active_embedder.embed([query_text])[0]
        ranked = active_index.search(query_vec, top_k=k)
    latency_ms = (time.perf_counter() - start) * 1000.0

    hits = [
        RetrievedPassage(
            passage_id=loaded_passages[idx]["passage_id"],
            title=loaded_passages[idx]["title"],
            text=loaded_passages[idx]["text"],
            score=score,
        )
        for idx, score in ranked
    ]
    return RetrievalResult(
        passages=hits,
        latency_ms=latency_ms,
        embedding_model=getattr(active_embedder, "model_name", active.embedding_model),
    )
