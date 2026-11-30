# Third-Party Disclosures

Disclosure log of third-party models, APIs, datasets, and major libraries used in NeuroRoute.

| Name | Type | Used for | Version/Source |
|------|------|----------|----------------|
| httpx | Python library | Synchronous HTTP client for OpenAI-compatible LLM calls and FastAPI TestClient | 0.29.0 (`https://www.python-httpx.org/`) |
| numpy | Python library | Vector normalization and brute-force dot-product dense retrieval index | 2.4.6 (`https://numpy.org/`) |
| sentence-transformers | Python library | Text embedding model loader and encoder | 6.3.0 (`https://www.sbert.net/`) |
| sentence-transformers/all-MiniLM-L6-v2 | Embedding model | 384-dimensional dense passage and query embeddings | Hugging Face (`sentence-transformers/all-MiniLM-L6-v2`) |
| SQuAD v1.1 (dev set) | Dataset | Local retrieval passage corpus and recall@k evaluation questions | CC BY-SA 4.0, Rajpurkar et al. (`https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json`) |
