"""Embedding interfaces and implementations for dense vector retrieval."""

import hashlib
import re
from typing import Protocol, runtime_checkable

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D float32 array, preserving zero vectors safely."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.size == 0:
        return arr
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return (arr / safe_norms).astype(np.float32)


@runtime_checkable
class Embedder(Protocol):
    """Protocol for converting text strings into normalized float32 vectors."""

    model_name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of strings into an L2-normalized (N, D) float32 array."""
        ...


class SentenceTransformerEmbedder:
    """Lazy-loading sentence-transformers embedder for production retrieval."""

    def __init__(
        self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    ) -> None:
        # Import lazily so importing this module never pulls in torch/transformers.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        dim_fn = getattr(
            self._model,
            "get_embedding_dimension",
            self._model.get_sentence_embedding_dimension,
        )
        self._dimension = int(dim_fn() or 0)

    def embed(self, texts: list[str]) -> np.ndarray:
        """Encode texts into an L2-normalized (N, D) float32 array."""
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return l2_normalize(np.asarray(vectors, dtype=np.float32))


class HashingEmbedder:
    """Deterministic bag-of-words hashing embedder for fast offline tests."""

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("Embedding dimension must be positive.")
        self.dim = dim
        self.model_name = f"hashing-{dim}"

    def embed(self, texts: list[str]) -> np.ndarray:
        """Hash lowercase alphanumeric tokens into normalized float32 vectors."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            for token in _TOKEN_RE.findall(text.lower()):
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                bucket = int.from_bytes(digest, "little") % self.dim
                matrix[row_idx, bucket] += 1.0
        return l2_normalize(matrix)
