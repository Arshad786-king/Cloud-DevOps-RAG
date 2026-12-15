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
import logging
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
from src.logging_utils import LOG_LEVELS, configure_logging
from src.security import DEFAULT_MAX_FILE_BYTES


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
    parser.add_argument(
        "--tokenizer",
        choices=("regex", "auto", "tiktoken"),
        default=None,
        help=(
            "Token strategy only: tokenizer to use. auto uses tiktoken when "
            "installed (default: regex)"
        ),
    )
    parser.add_argument(
        "--max-file-mb",
        type=float,
        default=None,
        help=(
            "Largest accepted file in MB (default: RAG_MAX_FILE_BYTES or "
            f"{DEFAULT_MAX_FILE_BYTES // (1024 * 1024)} MB, 0 disables the limit)"
        ),
    )
    parser.add_argument(
        "--allow-root",
        nargs="+",
        default=None,
        help=(
            "Extra folder that inputs may come from. Inputs must stay inside "
            "data/ or an --allow-root folder"
        ),
    )
    parser.add_argument(
        "--no-sandbox",
        action="store_true",
        help="Do not restrict inputs to data/ and --allow-root folders",
    )
    parser.add_argument(
        "--log-level",
        choices=LOG_LEVELS,
        default=None,
        help="Log level for the pipeline (default: RAG_LOG_LEVEL or WARNING)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Shortcut for --log-level DEBUG",
    )
    return parser


def sandbox_roots(
    extra_roots: list[str] | None,
    *,
    disabled: bool = False,
) -> list[Path] | None:
    """Return the folders that inputs may come from.

    The project ``data`` folder is always approved, so the default command
    works. Add more folders with ``--allow-root``. This blocks ``..``
    traversal and symlinks that leave an approved folder.

    Args:
        extra_roots: Folders from ``--allow-root``.
        disabled: ``True`` for ``--no-sandbox`` (no restriction).

    Returns:
        Approved roots, or ``None`` when the sandbox is disabled.
    """
    if disabled:
        return None
    roots: list[Path] = [DATA_DIR]
    for raw in extra_roots or []:
        roots.append(Path(raw).expanduser())
    return roots


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        configure_logging("DEBUG" if args.verbose else args.log_level)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    logging.getLogger(__name__).debug(
        "CLI started (strategy=%s, inputs=%d)", args.strategy, len(args.input)
    )

    chunk_kwargs: dict[str, object] = {}
    if args.strategy == "semantic":
        if args.embed_batch_size is not None:
            chunk_kwargs["embed_batch_size"] = args.embed_batch_size
        if args.embed_batch_delay is not None:
            chunk_kwargs["embed_batch_delay"] = args.embed_batch_delay
        if args.embed_max_retries is not None:
            chunk_kwargs["max_retries"] = args.embed_max_retries
    if args.strategy == "token" and args.tokenizer:
        chunk_kwargs["tokenizer"] = args.tokenizer

    max_file_bytes = (
        int(args.max_file_mb * 1024 * 1024) if args.max_file_mb is not None else None
    )

    print("Cloud & DevOps RAG - Week 1 ingestion")
    print("=" * 40)
    print(f"Strategy : {args.strategy} ({STRATEGY_LABELS[args.strategy]})")
    print(f"Inputs   : {', '.join(str(path) for path in args.input)}")
    print()

    try:
        pipeline = IngestionPipeline(
            strategy=args.strategy,
            chunk_size=args.chunk_size,
            chunk_overlap=args.overlap,
            output_path=args.output,
            recursive=not args.no_recursive,
            base_dir=BASE_DIR,
            chunk_kwargs=chunk_kwargs or None,
            allowed_roots=sandbox_roots(args.allow_root, disabled=args.no_sandbox),
            max_file_bytes=max_file_bytes,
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

        summary = pipeline.run(args.input, write=not args.no_write, append=args.append)
    except (ChunkConfigError, ValueError, PipelineError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        logging.getLogger(__name__).debug("Configuration error: %s", exc)
        return 2

    print(summary.format_report())
    print()
    print("Note: this stage only prepares chunks. Retrieval and answer")
    print("generation are future stages of the RAG application.")

    if any("outside the approved" in error["reason"] for error in summary.errors):
        print()
        print("hint: inputs are sandboxed to data/ by default. Add the folder")
        print("      with --allow-root, or disable the sandbox with --no-sandbox.")

    if summary.errors:
        return 1
    if summary.chunks_created == 0:
        print("warning: no chunks were created. Check the input paths.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
