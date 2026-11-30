"""Build data/corpus.jsonl and data/index/ from the raw SQuAD v1.1 dev file."""

import json
from pathlib import Path
import sys

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.config import load_settings  # noqa: E402
from app.retrieval.embedder import SentenceTransformerEmbedder  # noqa: E402
from app.retrieval.index import DenseIndex  # noqa: E402

_REPO_ROOT = _BACKEND_DIR.parent
_RAW_PATH = _REPO_ROOT / "data" / "raw" / "squad_dev_v1.1.json"


def extract_unique_passages(raw_path: Path) -> list[dict[str, str]]:
    """Extract unique SQuAD paragraphs in deterministic file order."""
    payload = json.loads(raw_path.read_text(encoding="utf-8"))
    seen_texts: set[str] = set()
    passages: list[dict[str, str]] = []

    for article in payload["data"]:
        title = str(article["title"])
        for para in article["paragraphs"]:
            text = str(para["context"])
            if text in seen_texts:
                continue
            seen_texts.add(text)
            passage_id = f"p{len(passages):06d}"
            passages.append(
                {
                    "passage_id": passage_id,
                    "title": title,
                    "text": text,
                }
            )
    return passages


def main() -> int:
    """Write corpus.jsonl, embed passages, and persist DenseIndex artifacts."""
    if not _RAW_PATH.exists():
        print(
            f"ERROR: Raw SQuAD file not found at {_RAW_PATH}. "
            "Run 'python backend/scripts/download_squad.py' first.",
            file=sys.stderr,
        )
        return 1

    cfg = load_settings()
    passages = extract_unique_passages(_RAW_PATH)

    cfg.corpus_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg.corpus_path.open("w", encoding="utf-8") as handle:
        for item in passages:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    embedder = SentenceTransformerEmbedder(model_name=cfg.embedding_model)
    index = DenseIndex.build(passages, embedder)
    index.save(cfg.index_dir)

    meta_text = (cfg.index_dir / "meta.json").read_text(encoding="utf-8")
    print(f"Wrote {len(passages)} unique passages to {cfg.corpus_path}")
    print(f"Saved dense index to {cfg.index_dir}")
    print(meta_text.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
