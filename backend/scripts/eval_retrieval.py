"""Evaluate dense retrieval recall@1/3/5 and mean latency on 300 SQuAD questions."""

from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.config import load_settings  # noqa: E402
from app.retrieval.service import load_corpus, retrieve  # noqa: E402

_REPO_ROOT = _BACKEND_DIR.parent
_RAW_PATH = _REPO_ROOT / "data" / "raw" / "squad_dev_v1.1.json"
_OUTPUT_PATH = _REPO_ROOT / "eval" / "results" / "retrieval_recall.json"
SEED = 42
SAMPLE_SIZE = 300


def collect_qa_pairs(
    raw_path: Path, text_to_id: dict[str, str]
) -> list[tuple[str, str]]:
    """Collect (question, gold_passage_id) pairs in deterministic SQuAD file order."""
    payload = json.loads(raw_path.read_text(encoding="utf-8"))
    pairs: list[tuple[str, str]] = []
    for article in payload["data"]:
        for para in article["paragraphs"]:
            gold_id = text_to_id[str(para["context"])]
            for qa in para["qas"]:
                pairs.append((str(qa["question"]), gold_id))
    return pairs


def main() -> int:
    """Sample 300 questions, compute recall@1/3/5 and latency, and save JSON report."""
    cfg = load_settings()
    if not _RAW_PATH.exists():
        print(
            f"ERROR: Raw dataset missing at {_RAW_PATH}. Run download_squad.py first.",
            file=sys.stderr,
        )
        return 1

    corpus = load_corpus(cfg.corpus_path)
    text_to_id = {item["text"]: item["passage_id"] for item in corpus}
    all_pairs = collect_qa_pairs(_RAW_PATH, text_to_id)

    rng = random.Random(SEED)
    sampled = rng.sample(all_pairs, min(SAMPLE_SIZE, len(all_pairs)))

    # Warm up the process-cached index and embedder once before per-query timing.
    _ = retrieve("warmup query", top_k=1, cfg=cfg)

    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_5 = 0
    latencies: list[float] = []

    for question_text, gold_id in sampled:
        result = retrieve(question_text, top_k=5, cfg=cfg)
        retrieved_ids = [p.passage_id for p in result.passages]
        latencies.append(result.latency_ms)
        if gold_id in retrieved_ids[:1]:
            hits_at_1 += 1
        if gold_id in retrieved_ids[:3]:
            hits_at_3 += 1
        if gold_id in retrieved_ids[:5]:
            hits_at_5 += 1

    n = len(sampled)
    report = {
        "seed": SEED,
        "sample_size": n,
        "embedding_model": cfg.embedding_model,
        "date": datetime.now(timezone.utc).isoformat(),
        "recall_at_1": round(hits_at_1 / n, 4),
        "recall_at_3": round(hits_at_3 / n, 4),
        "recall_at_5": round(hits_at_5 / n, 4),
        "mean_latency_ms": round(sum(latencies) / n, 3),
    }

    _OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    _OUTPUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"Results written to: {_OUTPUT_PATH}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
