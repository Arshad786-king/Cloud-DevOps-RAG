#!/usr/bin/env python
"""Chunking demonstration for the Cloud & DevOps RAG project.

Loads the sample knowledge base, runs every available chunking strategy and
prints chunk counts, length statistics, sample chunks and their metadata.

Semantic chunking needs GEMINI_API_KEY. Without a key it is skipped and the
other four strategies still run, fully offline.

Examples:
    python demo_chunking.py
    python demo_chunking.py --chunk-size 500 --overlap 50 --samples 2
    python demo_chunking.py --input data/devops --strategies fixed token
"""

from __future__ import annotations

import argparse
import sys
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
from src.loaders import DocumentLoader, LoadReport
from src.logging_utils import LOG_LEVELS, configure_logging

PREVIEW_LENGTH = 220


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Show how each chunking strategy splits the sample documents."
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
        "--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES),
        help="Strategies to run",
    )
    parser.add_argument(
        "--samples", type=int, default=1,
        help="Number of sample chunks to print per strategy",
    )
    parser.add_argument(
        "--log-level", choices=LOG_LEVELS, default=None,
        help="Log level for pipeline events (default: RAG_LOG_LEVEL or WARNING)",
    )
    return parser


def print_samples(chunks: Sequence[Document], count: int) -> None:
    if count <= 0 or not chunks:
        return
    print("  Samples:")
    step = max(1, len(chunks) // count)
    for chunk in list(chunks)[: count * step : step][:count]:
        metadata = chunk.metadata
        print(f"    - chunk_id  : {metadata.get('chunk_id')}")
        print(f"      index     : {metadata.get('chunk_index')}")
        print(f"      source    : {metadata.get('source')} "
              f"(category={metadata.get('category')})")
        if metadata.get("page"):
            print(f"      page      : {metadata['page']}")
        if metadata.get("heading_path"):
            print(f"      headings  : {metadata['heading_path']}")
        text = " ".join(chunk.page_content.split())
        if len(text) > PREVIEW_LENGTH:
            text = text[: PREVIEW_LENGTH - 3].rstrip() + "..."
        print(f"      text      : {text}")
        print()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)

    loader = DocumentLoader(base_dir=BASE_DIR)
    report: LoadReport = loader.load_paths(args.input)

    if not report.documents:
        print("No documents loaded. Check the input paths.")
        for error in report.errors:
            print(f"  - {error.path}: {error.reason}")
        return 1

    # Clean once per document, then tell the chunkers the text is clean.
    cleaned: list[Document] = []
    for document in report.documents:
        text = clean_text(document.page_content)
        if text.strip():
            cleaned.append(Document(page_content=text, metadata=dict(document.metadata)))

    print("Cloud & DevOps RAG - chunking demonstration")
    print("=" * 60)
    print(f"Inputs          : {', '.join(str(path) for path in args.input)}")
    print(f"Documents loaded: {len(cleaned)}")
    print(f"Total characters: {sum(len(doc.page_content) for doc in cleaned)}")
    print(f"Chunk size      : {args.chunk_size}")
    print(f"Chunk overlap   : {args.overlap}")
    if report.errors:
        print("Load errors     :")
        for error in report.errors:
            print(f"  - {error.path}: {error.reason}")
    if report.skipped:
        print(f"Skipped files   : {len(report.skipped)} "
              f"(unsupported or empty)")
    print()

    results: dict[str, list[Document]] = {}

    for position, strategy in enumerate(args.strategies, start=1):
        title = f"[{position}/{len(args.strategies)}] {STRATEGY_LABELS[strategy]}"
        print(title)
        print("-" * len(title))

        try:
            chunker = get_chunker(strategy, args.chunk_size, args.overlap)
            chunks = chunker.split_documents(cleaned, clean=False)
        except MissingAPIKeyError as exc:
            print(f"  skipped: {exc}")
            print()
            continue
        except (PipelineError, ValueError) as exc:
            print(f"  error  : {exc}")
            print()
            continue

        results[strategy] = chunks
        stats = length_stats([len(chunk.page_content) for chunk in chunks])
        print(f"  strategy      : {strategy}")
        print(f"  chunks        : {int(stats['count'])}")
        print(f"  min length    : {int(stats['min'])}")
        print(f"  max length    : {int(stats['max'])}")
        print(f"  average length: {float(stats['average']):.1f}")
        if chunks:
            categories = sorted({str(c.metadata.get("category")) for c in chunks})
            sources = sorted({str(c.metadata.get("source")) for c in chunks})
            print(f"  categories    : {', '.join(categories)}")
            print(f"  sources       : {len(sources)} files")
        print()
        print_samples(chunks, args.samples)

    # -- comparison --------------------------------------------------------
    print("Comparison")
    print("=" * 60)
    header = f"{'Strategy':<12} {'Chunks':>7} {'Min':>6} {'Max':>7} {'Avg':>8}"
    print(header)
    print("-" * len(header))
    for strategy in args.strategies:
        if strategy not in results:
            reason = (
                "not available (needs GEMINI_API_KEY)"
                if not has_gemini_api_key()
                else "not available (see message above)"
            )
            print(f"{strategy:<12} {'-':>7}  {reason}")
            continue
        stats = length_stats([len(chunk.page_content) for chunk in results[strategy]])
        print(
            f"{strategy:<12} {int(stats['count']):>7} {int(stats['min']):>6} "
            f"{int(stats['max']):>7} {float(stats['average']):>8.1f}"
        )

    print()
    print("Total chunks across available strategies: "
          f"{sum(len(chunks) for chunks in results.values())}")
    if not has_gemini_api_key():
        print()
        print("Semantic chunking was skipped because no Gemini API key was found.")
        print("Add GEMINI_API_KEY to your .env file to enable it.")
    print()
    print("This demo stops at chunking. Vector storage, retrieval and answer")
    print("generation are future stages of the RAG application.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
