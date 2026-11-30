"""Offline unit tests for dense retrieval embedder, index, and service."""

from pathlib import Path

import numpy as np
import pytest

from app.config import load_settings
from app.retrieval.embedder import HashingEmbedder
from app.retrieval.index import DenseIndex
from app.retrieval.service import _CACHE, retrieve
from app.schemas import RetrievalResult

_SAMPLE_DOCS = [
    {
        "passage_id": "p000000",
        "title": "Python",
        "text": "Python is a high-level programming language known for readability.",
    },
    {
        "passage_id": "p000001",
        "title": "FastAPI",
        "text": "FastAPI is a modern Python web framework for building APIs.",
    },
    {
        "passage_id": "p000002",
        "title": "SQLite",
        "text": "SQLite is a lightweight file-based relational database engine.",
    },
    {
        "passage_id": "p000003",
        "title": "Photosynthesis",
        "text": "Plants convert sunlight and carbon dioxide into glucose via photosynthesis.",
    },
    {
        "passage_id": "p000004",
        "title": "Apollo",
        "text": "Apollo 11 landed the first humans on the Moon in July 1969.",
    },
]


def test_hashing_embedder_deterministic_and_normalized() -> None:
    """HashingEmbedder produces identical unit-norm float32 vectors across calls."""
    embedder = HashingEmbedder(dim=128)
    texts = ["Python web API framework", "Lunar landing Apollo 11", ""]

    v1 = embedder.embed(texts)
    v2 = embedder.embed(texts)

    assert v1.dtype == np.float32
    assert v1.shape == (3, 128)
    assert np.array_equal(v1, v2)

    norms = np.linalg.norm(v1[:2], axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)
    assert np.allclose(v1[2], 0.0)


def test_index_build_and_top_k_ordering() -> None:
    """DenseIndex ranks the best matching document first on 5 small documents."""
    embedder = HashingEmbedder(dim=256)
    index = DenseIndex.build(_SAMPLE_DOCS, embedder)

    query_vec = embedder.embed(["SQLite relational database"])[0]
    hits = index.search(query_vec, top_k=3)

    assert len(hits) == 3
    assert hits[0][0] == 2  # SQLite passage
    scores = [score for _, score in hits]
    assert scores == sorted(scores, reverse=True)


def test_top_k_larger_than_corpus_returns_all_docs() -> None:
    """Requesting top_k > corpus size returns all available passages without error."""
    embedder = HashingEmbedder(dim=128)
    index = DenseIndex.build(_SAMPLE_DOCS, embedder)

    query_vec = embedder.embed(["Python framework"])[0]
    hits = index.search(query_vec, top_k=50)

    assert len(hits) == len(_SAMPLE_DOCS)


def test_save_load_round_trip_identical_search(tmp_path: Path) -> None:
    """Saving and reloading DenseIndex produces identical search results."""
    embedder = HashingEmbedder(dim=128)
    index = DenseIndex.build(_SAMPLE_DOCS, embedder)

    index_dir = tmp_path / "index"
    index.save(index_dir)
    loaded = DenseIndex.load(index_dir)

    query_vec = embedder.embed(["Apollo Moon 1969"])[0]
    assert loaded.search(query_vec, top_k=5) == index.search(query_vec, top_k=5)
    assert loaded.model_name == embedder.model_name


def test_embeddings_in_saved_index_are_normalized(tmp_path: Path) -> None:
    """Saved embeddings.npy rows are float32 and L2-normalized."""
    embedder = HashingEmbedder(dim=128)
    index = DenseIndex.build(_SAMPLE_DOCS, embedder)
    index.save(tmp_path / "index")

    saved = np.load(tmp_path / "index" / "embeddings.npy")
    assert saved.dtype == np.float32
    norms = np.linalg.norm(saved, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)


def test_retrieve_with_injected_embedder_and_index(tmp_path: Path) -> None:
    """retrieve() returns RetrievalResult with latency_ms >= 0 using injected components."""
    embedder = HashingEmbedder(dim=256)
    index = DenseIndex.build(_SAMPLE_DOCS, embedder)

    cfg = load_settings()
    cfg.corpus_path = tmp_path / "unused_corpus.jsonl"
    cfg.index_dir = tmp_path / "unused_index"

    result = retrieve(
        "sunlight glucose photosynthesis",
        top_k=2,
        cfg=cfg,
        embedder=embedder,
        index=index,
        passages=_SAMPLE_DOCS,
    )

    assert isinstance(result, RetrievalResult)
    assert result.latency_ms >= 0.0
    assert result.embedding_model == embedder.model_name
    assert len(result.passages) == 2
    assert result.passages[0].passage_id == "p000003"

    empty_result = retrieve(
        "   ",
        top_k=2,
        cfg=cfg,
        embedder=embedder,
        index=index,
        passages=_SAMPLE_DOCS,
    )
    assert empty_result.passages == []


def test_missing_index_files_raise_clear_error(tmp_path: Path) -> None:
    """retrieve() raises FileNotFoundError instructing user to run setup scripts."""
    _CACHE.clear()
    cfg = load_settings()
    cfg.corpus_path = tmp_path / "missing_corpus.jsonl"
    cfg.index_dir = tmp_path / "missing_index"

    with pytest.raises(FileNotFoundError) as exc_info:
        retrieve("test query", top_k=3, cfg=cfg)

    msg = str(exc_info.value)
    assert "download_squad.py" in msg
    assert "build_corpus_index.py" in msg
