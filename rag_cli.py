#!/usr/bin/env python
"""Week 1 ingestion command-line interface.

Load Cloud and DevOps documents, split them with one chunking strategy and
save the result as JSONL.

This tool only prepares data for retrieval. Retrieval and answer generation
are future stages of the RAG application.

Examples:
    python rag_cli.py
    python rag_cli.py --strategy fixed --chunk-size 500 --overlap 50
    python rag_cli.py -i data/cloud data/devops --strategy markdown
    python rag_cli.py --strategy semantic --chunk-size 1000
    python rag_cli.py --no-write
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.common import ChunkConfigError, PipelineError
from src.config import (
    BASE_DIR,
    DATA_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OUTPUT_FILE,
    STRATEGIES,
    STRATEGY_LABELS,
)
from src.ingestion import IngestionPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag_cli",
        description=(
            "Week 1 RAG data ingestion: load documents, chunk them and save "
            "JSONL. Retrieval, embeddings search and answer generation are "
            "future stages, not part of this tool."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-i",
        "--input",
        nargs="+",
        default=[str(DATA_DIR)],
        help="Input files and/or folders (searched recursively)",
    )
    parser.add_argument(
        "-s",
        "--strategy",
        choices=STRATEGIES,
        default="recursive",
        help="Chunking strategy",
    )
    parser.add_argument(
        "-c",
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help="Maximum chunk size (characters or tokens)",
    )
    parser.add_argument(
        "-o",
        "--overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help="Overlap between chunks",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help="JSONL output file",
    )
    parser.add_argument(
        "--category",
        default=None,
        help="Override the category for every loaded document",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to the output file instead of replacing it",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Run the pipeline without writing a file",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Do not search subfolders",
    )
    parser.add_argument(
        "--embed-batch-size",
        type=int,
        default=None,
        help=(
            "Semantic only: texts per Gemini embedding request "
            "(default: GEMINI_EMBED_BATCH_SIZE or 100)"
        ),
    )
    parser.add_argument(
        "--embed-batch-delay",
        type=float,
        default=None,
        help=(
            "Semantic only: seconds to wait between embedding requests "
            "(default: GEMINI_EMBED_BATCH_DELAY or 1.0)"
        ),
    )
    parser.add_argument(
        "--embed-max-retries",
        type=int,
        default=None,
        help=(
            "Semantic only: attempts per batch after a rate-limit error "
            "(default: GEMINI_EMBED_MAX_RETRIES or 4)"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    chunk_kwargs: dict[str, object] = {}
    if args.strategy == "semantic":
        if args.embed_batch_size is not None:
            chunk_kwargs["embed_batch_size"] = args.embed_batch_size
        if args.embed_batch_delay is not None:
            chunk_kwargs["embed_batch_delay"] = args.embed_batch_delay
        if args.embed_max_retries is not None:
            chunk_kwargs["max_retries"] = args.embed_max_retries

    pipeline = IngestionPipeline(
        strategy=args.strategy,
        chunk_size=args.chunk_size,
        chunk_overlap=args.overlap,
        output_path=args.output,
        recursive=not args.no_recursive,
        base_dir=BASE_DIR,
        chunk_kwargs=chunk_kwargs or None,
    )

    if args.category:
        # Apply the category override to every loaded document.
        original_load = pipeline.load

        def load_with_category(inputs):
            report = original_load(inputs)
            for document in report.documents:
                document.metadata["category"] = args.category
            return report

        pipeline.load = load_with_category  # type: ignore[method-assign]

    print("Cloud & DevOps RAG - Week 1 ingestion")
    print("=" * 40)
    print(f"Strategy : {args.strategy} ({STRATEGY_LABELS[args.strategy]})")
    print(f"Inputs   : {', '.join(str(path) for path in args.input)}")
    print()

    try:
        summary = pipeline.run(args.input, write=not args.no_write, append=args.append)
    except (ChunkConfigError, ValueError, PipelineError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(summary.format_report())
    print()
    print("Note: this stage only prepares chunks. Retrieval and answer")
    print("generation are future stages of the RAG application.")

    if summary.errors:
        return 1
    if summary.chunks_created == 0:
        print("warning: no chunks were created. Check the input paths.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
