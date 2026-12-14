#!/usr/bin/env python
"""Build or update the ChromaDB index from the Week 1 chunks file.

Examples:
    python indexing.py
    python indexing.py --status
    python indexing.py --rebuild
    python indexing.py --chunks output/chunks.jsonl --index-dir index

The chunks file is never changed. This script only reads it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.common import MissingAPIKeyError, PipelineError, QuotaExhaustedError, RateLimitError
from src.config import (
    DEFAULT_COLLECTION,
    INDEX_DIR,
    DEFAULT_OUTPUT_FILE,
)
from src.indexing import ChunksFileError, ChunkIndexer, Stage2Error, index_status

BANNER = "Cloud & DevOps Intelligent Knowledge Assistant - index builder"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="indexing.py",
        description=(
            "Create or update the local ChromaDB index from the Week 1 "
            "chunks JSONL file. Chunks that did not change are not embedded "
            "again."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help="Week 1 chunks file",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=INDEX_DIR,
        help="Folder for the local ChromaDB database",
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION,
        help="ChromaDB collection name",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete the collection and embed every chunk again",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Embed every chunk again but keep the collection",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show the index size and the last indexing run, then exit",
    )
    return parser


def show_status(index_dir: Path, collection: str) -> None:
    status = index_status(index_dir, collection)
    manifest = status["manifest"] or {}
    print(f"Index directory : {status['index_dir']}")
    print(f"Collection      : {status['collection']}")
    print(f"Chunks in index : {status['count']}")
    if manifest:
        print(f"Built from      : {manifest.get('chunks_file', 'unknown')}")
        print(f"Last indexed    : {manifest.get('indexed_at', 'unknown')}")
        print(f"Embedding model : {manifest.get('embedding_model', 'unknown')}")
    else:
        print("Last indexed    : never (no manifest found)")
    if status["count"] == 0:
        print("Status          : empty. Run `python indexing.py` to build it.")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    print(BANNER)
    print("=" * len(BANNER))
    print()

    if args.status:
        show_status(args.index_dir, args.collection)
        return 0

    indexer = ChunkIndexer(
        chunks_path=args.chunks,
        index_dir=args.index_dir,
        collection_name=args.collection,
    )
    try:
        stats = indexer.build(rebuild=args.rebuild, force=args.force)
    except ChunksFileError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except MissingAPIKeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (Stage2Error, PipelineError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # unexpected, but must not crash silently
        print(f"error: unexpected problem: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(stats.format_report())
    print()

    if stats.error:
        print("The index was not changed.", file=sys.stderr)
        return 1

    print("Next step: run `python ask.py` to ask questions in this terminal.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
