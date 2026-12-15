"""End-to-end ingestion pipeline.

Flow:
    Document Loading
    -> Text Cleaning (once per document)
    -> Chunking
    -> Metadata Preservation
    -> Chunk Validation
    -> Output Storage (JSONL, streamed)

The pipeline never stops on one bad file. Every problem is collected and
reported in the :class:`IngestionSummary`. Each stage is timed, and the
durations appear in the summary and in the log.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from langchain_core.documents import Document

from src.chunking import BaseChunker, TokenChunker, get_chunker
from src.common import (
    JSONSerializationError,
    MissingAPIKeyError,
    QuotaExhaustedError,
    RateLimitError,
    clean_text,
    is_valid_chunk_text,
    length_stats,
    utc_timestamp,
    write_jsonl,
)
from src.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OUTPUT_FILE,
    STRATEGIES,
    ChunkingConfig,
)
from src.loaders import DocumentLoader, LoadError, LoadReport
from src.logging_utils import Timings, format_context, log_event

logger = logging.getLogger(__name__)

REQUIRED_METADATA = ("source", "category", "strategy", "chunk_index", "chunk_id")


@dataclass
class IngestionSummary:
    """Result of one ingestion run."""

    strategy: str
    chunk_size: int
    chunk_overlap: int
    documents_loaded: int = 0
    documents_skipped: int = 0
    chunks_created: int = 0
    chunks_rejected: int = 0
    chunks_written: int = 0
    min_length: int = 0
    max_length: int = 0
    average_length: float = 0.0
    total_characters: int = 0
    categories: dict[str, int] = field(default_factory=dict)
    sources: dict[str, int] = field(default_factory=dict)
    errors: list[dict[str, str]] = field(default_factory=list)
    hints: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    output_path: str | None = None
    duration_seconds: float = 0.0
    started_at: str = field(default_factory=utc_timestamp)

    def as_dict(self) -> dict[str, Any]:
        """Return the summary as a JSON-friendly dictionary."""
        return {
            "strategy": self.strategy,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "documents_loaded": self.documents_loaded,
            "documents_skipped": self.documents_skipped,
            "chunks_created": self.chunks_created,
            "chunks_rejected": self.chunks_rejected,
            "chunks_written": self.chunks_written,
            "chunk_length": {
                "min": self.min_length,
                "max": self.max_length,
                "average": self.average_length,
                "total_characters": self.total_characters,
            },
            "categories": dict(self.categories),
            "sources": dict(self.sources),
            "errors": list(self.errors),
            "hints": list(self.hints),
            "skipped": list(self.skipped),
            "timings": dict(self.timings),
            "output_path": self.output_path,
            "duration_seconds": round(self.duration_seconds, 3),
            "started_at": self.started_at,
        }

    def format_report(self) -> str:
        """Return a readable multi-line report for the command line."""
        lines = [
            "Ingestion summary",
            "-----------------",
            f"Strategy        : {self.strategy}",
            f"Chunk size      : {self.chunk_size}",
            f"Chunk overlap   : {self.chunk_overlap}",
            f"Documents loaded: {self.documents_loaded}",
            f"Documents skipped: {self.documents_skipped}",
            f"Chunks created  : {self.chunks_created}",
            f"Chunks rejected : {self.chunks_rejected}",
            f"Chunks written  : {self.chunks_written}",
            f"Chunk length    : min={self.min_length} "
            f"max={self.max_length} avg={self.average_length}",
            f"Output file     : {self.output_path or '(not written)'}",
            f"Duration        : {self.duration_seconds:.2f}s",
        ]
        if self.timings:
            stage_text = ", ".join(
                f"{stage}={seconds:.3f}s" for stage, seconds in self.timings.items()
            )
            lines.append(f"Timings         : {stage_text}")
        if self.categories:
            lines.append(
                "Categories      : "
                + ", ".join(f"{name}={count}" for name, count in sorted(self.categories.items()))
            )
        if self.errors:
            lines.append("Errors:")
            lines.extend(f"  - {error['path']}: {error['reason']}" for error in self.errors)
        if self.hints:
            lines.append("What to do next:")
            lines.extend(f"  * {hint}" for hint in self.hints)
        if self.skipped:
            lines.append("Skipped files: " + ", ".join(self.skipped))
        return "\n".join(lines)


def chunk_to_record(chunk: Document) -> dict[str, Any]:
    """Convert a chunk document into a flat JSONL record.

    Top-level fields are easy to filter and index. The full original
    metadata is also kept under ``metadata`` so no information is lost.
    """
    metadata = dict(chunk.metadata)
    record: dict[str, Any] = {
        "chunk_id": metadata.get("chunk_id"),
        "chunk_index": metadata.get("chunk_index"),
        "strategy": metadata.get("strategy"),
        "source": metadata.get("source"),
        "source_path": metadata.get("source_path"),
        "file_type": metadata.get("file_type"),
        "category": metadata.get("category"),
        "chunk_length": len(chunk.page_content),
        "text": chunk.page_content,
        "metadata": metadata,
    }
    if "page" in metadata:
        record["page"] = metadata["page"]
    if "tokenizer" in metadata:
        record["tokenizer"] = metadata["tokenizer"]
    for heading_key in ("h1", "h2", "h3", "h4", "heading_path", "section_title", "title"):
        if heading_key in metadata:
            record[heading_key] = metadata[heading_key]
    return record


def validate_chunk(chunk: Document) -> tuple[bool, str]:
    """Check that a chunk is safe to store.

    Returns:
        ``(True, "")`` when valid, otherwise ``(False, reason)``.
    """
    if not is_valid_chunk_text(chunk.page_content):
        return False, "empty chunk text"
    missing = [
        key
        for key in REQUIRED_METADATA
        if chunk.metadata.get(key) in (None, "", [])
    ]
    if missing:
        return False, f"missing metadata: {', '.join(missing)}"
    if not isinstance(chunk.metadata.get("chunk_index"), int):
        return False, "chunk_index must be an integer"
    return True, ""


class IngestionPipeline:
    """Reusable ingestion pipeline for Cloud and DevOps documents.

    Args:
        strategy: Chunking strategy name.
        chunk_size: Maximum chunk size.
        chunk_overlap: Overlap between chunks.
        output_path: Destination JSONL file.
        loader: Optional pre-configured :class:`DocumentLoader`.
        chunker: Optional pre-built chunker (overrides ``strategy``).
        chunk_kwargs: Extra arguments for the chunker, such as ``embeddings``
            for semantic chunking.
        recursive: Search input folders recursively.
        allowed_roots: Approved input folders passed to the loader. Use this
            when the input paths come from a user.
        max_file_bytes: Largest accepted file for the loader.

    Example:
        >>> pipeline = IngestionPipeline(strategy="recursive", chunk_size=600)
        >>> summary = pipeline.run(["data/cloud"], output_path="output/chunks.jsonl")
    """

    def __init__(
        self,
        strategy: str = "recursive",
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        output_path: Path | str = DEFAULT_OUTPUT_FILE,
        *,
        loader: DocumentLoader | None = None,
        chunker: BaseChunker | None = None,
        chunk_kwargs: dict[str, Any] | None = None,
        recursive: bool = True,
        base_dir: Path | str | None = None,
        allowed_roots: Sequence[Path | str] | None = None,
        max_file_bytes: int | None = None,
    ) -> None:
        self.config = ChunkingConfig(
            strategy=strategy, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.output_path = Path(output_path)
        self.loader = loader or DocumentLoader(
            base_dir=base_dir,
            recursive=recursive,
            allowed_roots=allowed_roots,
            max_file_bytes=max_file_bytes,
        )
        self.chunker = chunker or get_chunker(
            strategy, chunk_size, chunk_overlap, **(chunk_kwargs or {})
        )

    # -- steps -------------------------------------------------------------

    def load(self, inputs: Sequence[Path | str]) -> LoadReport:
        """Load documents from files and folders."""
        return self.loader.load_paths(inputs)

    @staticmethod
    def clean(documents: Iterable[Document]) -> list[Document]:
        """Clean text and drop documents that become empty.

        This is the only place where a document is cleaned. The chunker is
        told that the text is already clean, so no text is cleaned twice.
        """
        cleaned: list[Document] = []
        dropped = 0
        for document in documents:
            text = clean_text(document.page_content)
            if not text.strip():
                dropped += 1
                continue
            cleaned.append(
                Document(page_content=text, metadata=dict(document.metadata))
            )
        logger.debug(
            "Cleaned documents (input=%d, kept=%d, dropped=%d)",
            len(cleaned) + dropped,
            len(cleaned),
            dropped,
        )
        return cleaned

    def chunk(
        self,
        documents: Sequence[Document],
        *,
        cleaned: bool = False,
    ) -> tuple[list[Document], int]:
        """Chunk documents and validate every chunk.

        Args:
            documents: Source documents.
            cleaned: Set ``True`` when the text was already cleaned, so the
                chunker does not clean it again.

        Returns:
            A ``(valid_chunks, rejected_count)`` tuple.
        """
        raw_chunks = self.chunker.split_documents(documents, clean=not cleaned)
        valid: list[Document] = []
        rejected = 0
        seen_ids: set[str] = set()

        for chunk in raw_chunks:
            ok, reason = validate_chunk(chunk)
            if not ok:
                rejected += 1
                logger.debug(
                    "Rejected chunk (source=%s, reason=%s)",
                    chunk.metadata.get("source"),
                    reason,
                )
                continue
            chunk_id = str(chunk.metadata["chunk_id"])
            if chunk_id in seen_ids:
                rejected += 1
                logger.debug("Rejected duplicate chunk (chunk_id=%s)", chunk_id)
                continue
            seen_ids.add(chunk_id)
            valid.append(chunk)
        return valid, rejected

    def store(
        self,
        chunks: Sequence[Document],
        output_path: Path | str | None = None,
        *,
        append: bool = False,
    ) -> Path:
        """Write chunks to a JSONL file and return the file path.

        Records are generated lazily, so a large chunk set is never copied
        into a second full list in memory.
        """
        target = Path(output_path) if output_path else self.output_path
        records = (chunk_to_record(chunk) for chunk in chunks)
        return write_jsonl(target, records, append=append)

    # -- full pipeline -----------------------------------------------------

    def run(
        self,
        inputs: Sequence[Path | str],
        output_path: Path | str | None = None,
        *,
        write: bool = True,
        append: bool = False,
    ) -> IngestionSummary:
        """Run the complete pipeline and return a summary.

        Args:
            inputs: Files and/or folders to ingest.
            output_path: Override the configured JSONL destination.
            write: Set ``False`` to run without writing a file.
            append: Add to an existing JSONL file instead of replacing it.
        """
        started = time.perf_counter()
        timings = Timings()
        summary = IngestionSummary(
            strategy=self.strategy,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )
        log_event(
            logger,
            logging.INFO,
            "Ingestion started",
            strategy=self.strategy,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            inputs=len(inputs),
        )

        try:
            with timings.stage("load"):
                report = self.load(inputs)
        except Exception as exc:  # pragma: no cover - defensive
            summary.errors.append({"path": "(inputs)", "reason": str(exc)})
            summary.timings = timings.as_dict()
            summary.duration_seconds = time.perf_counter() - started
            logger.error("Ingestion stopped while loading inputs: %s", exc)
            return summary

        summary.documents_loaded = len(report.documents)
        summary.documents_skipped = len(report.skipped)
        summary.skipped = list(report.skipped)
        summary.errors = [error.as_dict() for error in report.errors]
        log_event(
            logger,
            logging.INFO,
            "Documents loaded",
            files=report.file_count,
            documents=summary.documents_loaded,
            skipped=summary.documents_skipped,
            errors=len(report.errors),
        )
        for error in report.errors:
            logger.warning(
                "Load error (path=%s, reason=%s)", error.path, error.reason
            )

        with timings.stage("clean"):
            cleaned = self.clean(report.documents)
        dropped = len(report.documents) - len(cleaned)
        summary.documents_skipped += dropped
        if dropped:
            logger.warning(
                "Documents with no usable text were skipped (count=%d)", dropped
            )

        for document in cleaned:
            category = str(document.metadata.get("category") or "general")
            summary.categories[category] = summary.categories.get(category, 0) + 1

        try:
            with timings.stage("chunk"):
                chunks, rejected = self.chunk(cleaned, cleaned=True)
        except (QuotaExhaustedError, RateLimitError) as exc:
            # Stop clearly. Never swap in another strategy silently.
            summary.errors.append(
                {"path": "(semantic chunking)", "reason": str(exc)}
            )
            summary.hints.append(
                "Semantic chunking stopped, so no chunks were written. "
                "No other strategy was used. To work without Gemini, run "
                "with --strategy fixed, recursive, token or markdown."
            )
            summary.timings = timings.as_dict()
            summary.duration_seconds = time.perf_counter() - started
            logger.error("Semantic chunking stopped: %s", exc)
            return summary
        except MissingAPIKeyError as exc:
            summary.errors.append({"path": "(api key)", "reason": str(exc)})
            summary.hints.append(
                "Set GEMINI_API_KEY in your .env file for semantic chunking, "
                "or run with --strategy fixed, recursive, token or markdown."
            )
            summary.timings = timings.as_dict()
            summary.duration_seconds = time.perf_counter() - started
            logger.error("Semantic chunking needs a Gemini API key: %s", exc)
            return summary
        except Exception as exc:
            summary.errors.append(
                {"path": "(chunking)", "reason": f"{type(exc).__name__}: {exc}"}
            )
            summary.timings = timings.as_dict()
            summary.duration_seconds = time.perf_counter() - started
            logger.error(
                "Chunking failed (strategy=%s): %s",
                self.strategy,
                exc,
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )
            return summary

        summary.chunks_created = len(chunks) + rejected
        summary.chunks_rejected = rejected
        log_event(
            logger,
            logging.INFO,
            "Chunks created",
            strategy=self.strategy,
            documents=len(cleaned),
            chunks=len(chunks),
            rejected=rejected,
        )

        stats = length_stats([len(chunk.page_content) for chunk in chunks])
        summary.min_length = int(stats["min"])
        summary.max_length = int(stats["max"])
        summary.average_length = float(stats["average"])
        summary.total_characters = int(stats["total"])

        for chunk in chunks:
            source = str(chunk.metadata.get("source") or "unknown")
            summary.sources[source] = summary.sources.get(source, 0) + 1

        if write and chunks:
            try:
                with timings.stage("write"):
                    destination = self.store(chunks, output_path, append=append)
                summary.output_path = str(destination)
                summary.chunks_written = len(chunks)
                logger.info(
                    "JSONL written (records=%d, path=%s, append=%s)",
                    len(chunks),
                    destination,
                    append,
                )
            except (OSError, JSONSerializationError) as exc:
                summary.errors.append(
                    {"path": str(output_path or self.output_path), "reason": str(exc)}
                )
                logger.error(
                    "Could not write the JSONL output (path=%s): %s",
                    output_path or self.output_path,
                    exc,
                )

        summary.timings = timings.as_dict()
        summary.duration_seconds = time.perf_counter() - started
        log_event(
            logger,
            logging.INFO,
            "Ingestion finished",
            strategy=self.strategy,
            chunks_written=summary.chunks_written,
            rejected=summary.chunks_rejected,
            errors=len(summary.errors),
            duration_s=f"{summary.duration_seconds:.2f}",
        )
        return summary


def run_ingestion(
    inputs: Sequence[Path | str],
    strategy: str = "recursive",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    output_path: Path | str = DEFAULT_OUTPUT_FILE,
    *,
    append: bool = False,
    chunk_kwargs: dict[str, Any] | None = None,
    base_dir: Path | str | None = None,
    allowed_roots: Sequence[Path | str] | None = None,
    max_file_bytes: int | None = None,
) -> IngestionSummary:
    """One-call helper to ingest documents with a chosen strategy."""
    if strategy not in STRATEGIES:
        raise ValueError(
            f"Unknown strategy {strategy!r}. Choose from: {', '.join(STRATEGIES)}"
        )
    pipeline = IngestionPipeline(
        strategy=strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        output_path=output_path,
        chunk_kwargs=chunk_kwargs,
        base_dir=base_dir,
        allowed_roots=allowed_roots,
        max_file_bytes=max_file_bytes,
    )
    return pipeline.run(inputs, append=append)


__all__ = [
    "IngestionPipeline",
    "IngestionSummary",
    "chunk_to_record",
    "validate_chunk",
    "run_ingestion",
    "TokenChunker",
    "LoadError",
]
