"""NumPy brute-force dense vector index for normalized passage embeddings."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from app.retrieval.embedder import Embedder, l2_normalize


class DenseIndex:
    """In-memory dense vector index backed by embeddings.npy and meta.json."""

    def __init__(
        self,
        embeddings: np.ndarray,
        model_name: str,
        built_at: Optional[str] = None,
        normalize: bool = True,
    ) -> None:
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError("Index embeddings must be a 2D array.")
        self.embeddings = l2_normalize(arr) if (normalize and arr.shape[0] > 0) else arr
        self.model_name = model_name
        self.built_at = built_at or datetime.now(timezone.utc).isoformat()

    @classmethod
    def build(
        cls,
        passages: Sequence[Union[Mapping[str, Any], str]],
        embedder: Embedder,
    ) -> "DenseIndex":
        """Embed all passages and construct a normalized DenseIndex."""
        texts = [
            item if isinstance(item, str) else str(item["text"])
            for item in passages
        ]
        vectors = embedder.embed(texts)
        return cls(
            embeddings=vectors,
            model_name=getattr(embedder, "model_name", "unknown"),
        )

    def save(self, index_dir: Union[str, Path]) -> None:
        """Persist embeddings.npy and meta.json into index_dir."""
        target = Path(index_dir)
        target.mkdir(parents=True, exist_ok=True)

        np.save(target / "embeddings.npy", self.embeddings.astype(np.float32))
        meta = {
            "model_name": self.model_name,
            "count": int(self.embeddings.shape[0]),
            "dimension": int(self.embeddings.shape[1]),
            "built_at": self.built_at,
        }
        (target / "meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, index_dir: Union[str, Path]) -> "DenseIndex":
        """Load a DenseIndex from embeddings.npy and meta.json inside index_dir."""
        source = Path(index_dir)
        emb_path = source / "embeddings.npy"
        meta_path = source / "meta.json"
        if not emb_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Index files missing in {source}. Expected embeddings.npy and meta.json."
            )

        embeddings = np.load(emb_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return cls(
            embeddings=embeddings,
            model_name=str(meta["model_name"]),
            built_at=str(meta.get("built_at", "")),
            normalize=False,
        )

    def search(
        self, query_embedding: np.ndarray, top_k: int
    ) -> list[tuple[int, float]]:
        """Return up to top_k (passage_index, cosine_score) pairs via dot product."""
        if top_k <= 0 or self.embeddings.shape[0] == 0:
            return []

        query_vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        if query_vec.size == 0 or float(np.linalg.norm(query_vec)) == 0.0:
            return []

        query_vec = l2_normalize(query_vec.reshape(1, -1))[0]
        scores = self.embeddings @ query_vec
        k = min(top_k, int(self.embeddings.shape[0]))
        ranked_indices = np.argsort(-scores, kind="stable")[:k]
        return [(int(idx), float(scores[idx])) for idx in ranked_indices]
