#!/usr/bin/env python
"""Compare the five chunking strategies on the same documents.

The comparison reports chunk counts, chunk lengths and simple text-coverage
checks. It is NOT a retrieval accuracy benchmark: no embeddings search and no
answer quality are measured here.

Example:
    python compare_all.py
    python compare_all.py --chunk-size 500 --overlap 50
    python compare_all.py --input data/devops --include-semantic
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Sequence

from langchain_core.documents import Document

from src.chunking import get_chunker
from src.common import MissingAPIKeyError, PipelineError, clean_text, length_stats
from src.config import (
    BASE_DIR,
    DATA_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    STRATEGIES,
    STRATEGY_LABELS,
    has_gemini_api_key,
)
from src.loaders import DocumentLoader
from src.logging_utils import LOG_LEVELS, configure_logging

_WORD_RE = re.compile(r"[a-z0-9_]+")


def vocabulary(text: str) -> set[str]:
    """Return the set of lower-case words in ``text``."""
    return set(_WORD_RE.findall(text.lower()))


def coverage(source_words: set[str], chunks: Sequence[Document]) -> float:
    """Fraction of source words that appear in at least one chunk."""
    if not source_words:
        return 0.0
    chunk_words: set[str] = set()
    for chunk in chunks:
        chunk_words.update(vocabulary(chunk.page_content))
    return len(source_words & chunk_words) / len(source_words)


def character_coverage(source_text: str, chunks: Sequence[Document]) -> float:
    """Ratio of chunk characters to source characters (overlap can exceed 1)."""
    if not source_text:
        return 0.0
    return sum(len(chunk.page_content) for chunk in chunks) / len(source_text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare chunking strategies (Week 1 data preparation only)."
    )
    parser.add_argument(
        "-i", "--input", nargs="+", default=[str(DATA_DIR)],
        help="Input files and/or folders",
    )
    parser.add_argument(
        "-c", "--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
        help="Maximum chunk size",
    )
    parser.add_argument(
        "-o", "--overlap", type=int, default=DEFAULT_CHUNK_OVERLAP,
        help="Overlap between chunks",
    )
    parser.add_argument(
        "--include-semantic", action="store_true",
        help="Run semantic chunking too (needs GEMINI_API_KEY)",
    )
    parser.add_argument(
        "--log-level", choices=LOG_LEVELS, default=None,
        help="Log level for pipeline events (default: RAG_LOG_LEVEL or WARNING)",
    )
    args = parser.parse_args(argv)
    configure_logging(args.log_level)

    loader = DocumentLoader(base_dir=BASE_DIR)
    report = loader.load_paths(args.input)
    documents = [doc for doc in report.documents]

    if not documents:
        print("No documents loaded. Check the input paths.")
        for error in report.errors:
            print(f"  - {error.path}: {error.reason}")
        return 1

    # Clean once per document, then tell the chunkers the text is clean.
    cleaned: list[Document] = []
    for document in documents:
        text = clean_text(document.page_content)
        if text.strip():
            cleaned.append(Document(page_content=text, metadata=document.metadata))
    source_text = "\n".join(doc.page_content for doc in cleaned)
    source_words = vocabulary(source_text)

    print("Chunking strategy comparison")
    print("=" * 96)
    print(f"Documents: {len(cleaned)}   chunk_size={args.chunk_size}   overlap={args.overlap}")
    if report.errors:
        print(f"Load errors: {len(report.errors)} (see rag_cli.py summary)")
    print()
    header = (
        f"{'Strategy':<12} {'Chunks':>7} {'Min':>6} {'Max':>7} {'Avg':>8} "
        f"{'Words':>7} {'Word cov.':>10} {'Char ratio':>11}"
    )
    print(header)
    print("-" * 96)

    skip_semantic = "semantic" not in STRATEGIES or not has_gemini_api_key()

    for strategy in STRATEGIES:
        if strategy == "semantic" and (skip_semantic or not args.include_semantic):
            if skip_semantic:
                print(f"{strategy:<12} {'skipped':>7}  (no GEMINI_API_KEY configured)")
            else:
                print(f"{strategy:<12} {'skipped':>7}  (use --include-semantic)")
            continue

        try:
            chunker = get_chunker(strategy, args.chunk_size, args.overlap)
            chunks = chunker.split_documents(cleaned, clean=False)
        except MissingAPIKeyError as exc:
            print(f"{strategy:<12} {'skipped':>7}  ({exc})")
            continue
        except PipelineError as exc:
            print(f"{strategy:<12} {'error':>7}  ({exc})")
            continue

        stats = length_stats([len(chunk.page_content) for chunk in chunks])
        chunk_words = sum(len(vocabulary(chunk.page_content)) for chunk in chunks)
        word_cov = coverage(source_words, chunks)
        char_ratio = character_coverage(source_text, chunks)
        print(
            f"{strategy:<12} {int(stats['count']):>7} {int(stats['min']):>6} "
            f"{int(stats['max']):>7} {float(stats['average']):>8.1f} "
            f"{chunk_words:>7} {word_cov:>9.1%} {char_ratio:>11.2f}"
        )

    print()
    print("How to read this table")
    print("- Chunks      : number of chunks produced by the strategy.")
    print("- Words       : sum of unique words per chunk (repeated words count again).")
    print("- Word cov.   : share of source words that appear in at least one chunk.")
    print("                A high value means no vocabulary was lost.")
    print("- Char ratio  : total chunk characters divided by source characters.")
    print("                Values above 1.0 come from overlap and repeated headers.")
    print()
    print("Differences between strategies are expected. This table does not")
    print("measure retrieval quality or answer accuracy. Vector storage and")
    print("semantic search are future stages of the project.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
