"""Cloud & DevOps RAG data ingestion pipeline (Week 1).

Public modules:
    common        - shared helpers, text cleaning and chunk validation
    config        - paths, settings, environment variables, embeddings factory
    security      - extension, size and path checks (input sandbox)
    logging_utils - logging setup, secret redaction and stage timings
    loaders       - PDF / TXT / Markdown document loading with metadata
    chunking      - five chunking strategies
    ingestion     - the end-to-end ingestion pipeline and JSONL storage
"""

from src.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, STRATEGIES

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_CHUNK_OVERLAP",
    "STRATEGIES",
]

__version__ = "1.1.0"
