#!/usr/bin/env python
"""Interactive terminal assistant for the Cloud & DevOps knowledge base.

Examples:
    python ask.py
    python ask.py "What is AWS EC2?"
    python ask.py --category devops "Explain Docker containers"
    python ask.py --top-k 5 --min-score 0.35

The assistant reads the local ChromaDB index and answers with Gemini.
It never executes commands from documents or from answers.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.answering import (
    INSUFFICIENT_MESSAGE,
    AnswerError,
    Answerer,
)
from src.common import MissingAPIKeyError, PipelineError, QuotaExhaustedError, RateLimitError
from src.config import (
    DEFAULT_COLLECTION,
    INDEX_DIR,
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    has_gemini_api_key,
)
from src.indexing import index_status
from src.retrieval import (
    RetrievalError,
    Retriever,
    format_chunks,
    format_sources,
)

TITLE = "Cloud & DevOps Intelligent Knowledge Assistant"
PROMPT = "Enter your question (type 'exit' to quit): "
EXIT_WORDS = {"exit", "quit"}


def safe_print(text: str = "") -> None:
    """Print text even when the Windows console cannot encode a character."""
    try:
        print(text)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(text.encode(encoding, errors="replace").decode(encoding, errors="replace"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ask.py",
        description=(
            "Ask questions about the Cloud and DevOps documents. The answer "
            "comes only from the local knowledge base. Run `python indexing.py` "
            "first to build the index."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "question",
        nargs="?",
        default=None,
        help="Ask one question and exit. Without it, the assistant stays open.",
    )
    parser.add_argument(
        "-k", "--top-k", type=int, default=DEFAULT_TOP_K,
        help="Number of chunks to retrieve (1-20)",
    )
    parser.add_argument(
        "--min-score", type=float, default=DEFAULT_MIN_SCORE,
        help="Minimum cosine similarity for a retrieved chunk",
    )
    parser.add_argument(
        "--category", default=None,
        help="Only search one category, for example cloud or devops",
    )
    parser.add_argument(
        "--no-context", action="store_true",
        help="Do not show the retrieved chunk previews",
    )
    parser.add_argument(
        "--index-dir", type=Path, default=INDEX_DIR,
        help="Folder of the local ChromaDB index",
    )
    parser.add_argument(
        "--collection", default=DEFAULT_COLLECTION,
        help="ChromaDB collection name",
    )
    return parser


class Assistant:
    """One terminal session: retrieval plus answer generation."""

    def __init__(
        self,
        retriever: Retriever,
        answerer: Answerer,
        *,
        show_context: bool = True,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
        category: str | None = None,
    ) -> None:
        self.retriever = retriever
        self.answerer = answerer
        self.show_context = show_context
        self.top_k = top_k
        self.min_score = min_score
        self.category = category

    def handle(self, question: str) -> bool:
        """Answer one question. Returns ``False`` only for a fatal problem."""
        safe_print()
        safe_print(f"You asked: {question}")
        safe_print()

        try:
            result = self.retriever.search(
                question,
                top_k=self.top_k,
                min_score=self.min_score,
                category=self.category,
            )
        except ValueError as exc:
            safe_print(f"Please change the question: {exc}")
            safe_print()
            return True
        except MissingAPIKeyError as exc:
            safe_print(f"Cannot search: {exc}")
            safe_print("Add GEMINI_API_KEY to your .env file, then start again.")
            safe_print()
            return False
        except QuotaExhaustedError as exc:
            safe_print(f"Gemini quota problem: {exc}")
            safe_print("The index is not changed. Try again after the quota resets.")
            safe_print()
            return True
        except RateLimitError as exc:
            safe_print(f"Gemini rate limit: {exc}")
            safe_print("Wait one minute, then ask again.")
            safe_print()
            return True
        except RetrievalError as exc:
            safe_print(f"Search failed: {exc}")
            safe_print()
            return False

        if self.show_context:
            safe_print(format_chunks(result.chunks))
            safe_print()

        if not result.has_context:
            safe_print(INSUFFICIENT_MESSAGE)
            if result.reason:
                safe_print(f"Reason: {result.reason}")
            safe_print()
            return True

        try:
            answer = self.answerer.answer(
                result.question, result.chunks, result.reason
            )
        except MissingAPIKeyError as exc:
            safe_print(f"Cannot generate an answer: {exc}")
            safe_print("Add GEMINI_API_KEY to your .env file, then start again.")
            safe_print()
            return False
        except QuotaExhaustedError as exc:
            safe_print(f"Gemini quota problem: {exc}")
            safe_print()
            return True
        except RateLimitError as exc:
            safe_print(f"Gemini rate limit: {exc}")
            safe_print()
            return True
        except AnswerError as exc:
            safe_print(f"Answer failed: {exc}")
            safe_print()
            return True
        except Exception as exc:  # defensive: never crash the session
            safe_print(f"Unexpected problem: {type(exc).__name__}: {exc}")
            safe_print()
            return True

        safe_print("Answer:")
        safe_print(answer.text)
        safe_print()
        if answer.insufficient:
            if result.reason:
                safe_print(f"Reason: {result.reason}")
            safe_print()
            return True

        safe_print(format_sources(result.chunks))
        safe_print()
        return True


def run_interactive(assistant: Assistant) -> int:
    safe_print("Type a question about Cloud or DevOps.")
    safe_print("Type 'exit' or 'quit' to stop.")
    safe_print()
    while True:
        try:
            raw = input(PROMPT)
        except EOFError:
            safe_print()
            safe_print("Input closed. Goodbye.")
            return 0
        except KeyboardInterrupt:
            safe_print()
            safe_print("Goodbye.")
            return 0

        question = raw.strip()
        if not question:
            safe_print("Please type a question, or type 'exit' to quit.")
            safe_print()
            continue
        if question.lower() in EXIT_WORDS:
            safe_print("Goodbye.")
            return 0
        if not assistant.handle(question):
            safe_print("Stopping. Fix the problem above, then run `python ask.py` again.")
            return 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.top_k < 1 or args.top_k > 20:
        print("error: --top-k must be between 1 and 20.", file=sys.stderr)
        return 2
    if not -1.0 <= args.min_score <= 1.0:
        print("error: --min-score must be between -1.0 and 1.0.", file=sys.stderr)
        return 2

    safe_print("=" * 60)
    safe_print(f"  {TITLE}")
    safe_print("=" * 60)
    safe_print()

    status = index_status(args.index_dir, args.collection)
    manifest = status["manifest"] or {}
    safe_print(f"Index status    : {status['count']} chunks in {status['index_dir']}")
    if manifest:
        safe_print(f"Built from      : {manifest.get('chunks_file', 'unknown')}")
        safe_print(f"Last indexed    : {manifest.get('indexed_at', 'unknown')}")
        safe_print(f"Embedding model : {manifest.get('embedding_model', 'unknown')}")
    if not status["exists"]:
        safe_print("No index yet. Run `python indexing.py` first, then start again.")
        return 1

    if not has_gemini_api_key():
        safe_print()
        safe_print("No GEMINI_API_KEY found. Add it to your .env file first.")
        return 2

    safe_print()
    retriever = Retriever(
        index_dir=args.index_dir,
        collection_name=args.collection,
        min_score=args.min_score,
    )
    answerer = Answerer()
    assistant = Assistant(
        retriever,
        answerer,
        show_context=not args.no_context,
        top_k=args.top_k,
        min_score=args.min_score,
        category=args.category,
    )

    if args.question:
        assistant.handle(args.question.strip())
        return 0

    return run_interactive(assistant)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except PipelineError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
