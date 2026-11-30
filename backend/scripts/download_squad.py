"""Download and validate the SQuAD v1.1 dev dataset into data/raw/."""

from pathlib import Path
import json
import sys

import httpx

SQUAD_DEV_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_OUTPUT_PATH = _REPO_ROOT / "data" / "raw" / "squad_dev_v1.1.json"


def validate_squad_payload(payload: dict) -> tuple[int, int, int]:
    """Validate SQuAD v1.1 JSON structure and return (articles, paragraphs, questions)."""
    articles = payload.get("data")
    if not isinstance(articles, list) or not articles:
        raise ValueError("Invalid SQuAD JSON: missing non-empty 'data' list.")

    paragraph_count = 0
    question_count = 0
    for article in articles:
        if not isinstance(article, dict) or "title" not in article:
            raise ValueError("Invalid SQuAD JSON: article missing 'title'.")
        paragraphs = article.get("paragraphs")
        if not isinstance(paragraphs, list):
            raise ValueError("Invalid SQuAD JSON: article missing 'paragraphs' list.")
        for para in paragraphs:
            if not isinstance(para, dict) or not isinstance(para.get("context"), str):
                raise ValueError("Invalid SQuAD JSON: paragraph missing string 'context'.")
            qas = para.get("qas")
            if not isinstance(qas, list):
                raise ValueError("Invalid SQuAD JSON: paragraph missing 'qas' list.")
            paragraph_count += 1
            question_count += len(qas)

    return len(articles), paragraph_count, question_count


def main() -> int:
    """Download SQuAD v1.1 dev set, verify structure, and print dataset counts."""
    _OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    try:
        with httpx.Client(timeout=60.0, follow_redirects=True) as client:
            response = client.get(SQUAD_DEV_URL)
            response.raise_for_status()
        payload = response.json()
        article_count, paragraph_count, question_count = validate_squad_payload(payload)
    except (httpx.HTTPError, ValueError) as exc:
        print(f"ERROR: Failed to download or validate SQuAD v1.1 dev set: {exc}", file=sys.stderr)
        return 1

    _OUTPUT_PATH.write_bytes(response.content)
    print(f"Saved: {_OUTPUT_PATH}")
    print(
        f"articles={article_count} paragraphs={paragraph_count} questions={question_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
