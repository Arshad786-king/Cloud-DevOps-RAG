"""Shared helpers for the RAG ingestion pipeline.

This module contains small, reusable functions that do not depend on
LangChain. They are used by the loaders, the chunkers and the pipeline.

The most important function is :func:`clean_text`. It removes noise from a
document but keeps code indentation, Markdown structure and shell scripts
byte-for-byte safe.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

logger = logging.getLogger(__name__)

MIN_CHUNK_LENGTH = 1
"""Smallest allowed chunk length (characters) after cleaning."""

MAX_PREVIEW_LENGTH = 160
"""Default length of a text preview in reports."""


class PipelineError(Exception):
    """Base class for expected, user-facing pipeline errors."""


class UnsupportedFileTypeError(PipelineError):
    """Raised when a file extension is not supported by the loaders."""


class CorruptedDocumentError(PipelineError):
    """Raised when a document cannot be parsed (for example a broken PDF)."""


class MissingAPIKeyError(PipelineError):
    """Raised when a feature needs an API key that is not configured."""


class RateLimitError(PipelineError):
    """Raised when the embedding API keeps answering with HTTP 429.

    The request may work again later, but retrying has stopped.
    """


class QuotaExhaustedError(PipelineError):
    """Raised when the embedding quota is used up.

    Retrying does not help, so the call stops at once.
    """


class ChunkConfigError(ValueError):
    """Raised for invalid chunk size / overlap settings."""


class JSONSerializationError(PipelineError):
    """Raised when a chunk record cannot be converted to JSON."""


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^\s*(```|~~~)")


def clean_text(text: str | None) -> str:
    """Normalize whitespace without changing meaningful content.

    The function is intentionally conservative:

    * line endings are normalized to ``\n``;
    * zero-width characters and non-breaking spaces are removed/replaced;
    * trailing spaces and tabs are removed from every line, but leading
      indentation is kept so Python, shell and Terraform code stays valid;
    * runs of blank lines are reduced to a single blank line, which keeps
      Markdown paragraphs and fenced code blocks intact;
    * no characters inside fenced code blocks are touched.

    Args:
        text: Raw document text. ``None`` is accepted and returns ``""``.

    Returns:
        The cleaned text, or ``""`` when the input has no content.
    """
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = (
        normalized.replace("\u00a0", " ")
        .replace("\ufeff", "")
        .replace("\u200b", "")
        .replace("\u200c", "")
        .replace("\u200d", "")
    )

    lines = [line.rstrip(" \t") for line in normalized.split("\n")]

    result: list[str] = []
    blank_run = 0
    for line in lines:
        if line.strip() == "":
            blank_run += 1
            if blank_run > 1:
                continue
            result.append("")
            continue
        blank_run = 0
        result.append(line)

    cleaned = "\n".join(result).strip("\n").rstrip()
    return cleaned


def is_fenced_code_start(line: str) -> bool:
    """Return ``True`` when ``line`` opens or closes a Markdown code fence."""
    return bool(_FENCE_RE.match(line))


def preview(text: str, max_length: int = MAX_PREVIEW_LENGTH) -> str:
    """Return a single-line preview of ``text`` for reports and logs."""
    flat = " ".join((text or "").split())
    if len(flat) <= max_length:
        return flat
    return flat[: max_length - 3].rstrip() + "..."


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def validate_chunk_settings(chunk_size: int, chunk_overlap: int) -> tuple[int, int]:
    """Validate chunk size and overlap settings.

    Args:
        chunk_size: Maximum number of units (characters or tokens) per chunk.
        chunk_overlap: Number of units shared between neighbouring chunks.

    Returns:
        The settings as a ``(chunk_size, chunk_overlap)`` tuple.

    Raises:
        ChunkConfigError: If a value is not an integer, is negative, is zero
            for ``chunk_size``, or if the overlap is not smaller than the size.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise ChunkConfigError(f"chunk_size must be an integer, got {chunk_size!r}")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
        raise ChunkConfigError(
            f"chunk_overlap must be an integer, got {chunk_overlap!r}"
        )
    if chunk_size <= 0:
        raise ChunkConfigError(f"chunk_size must be greater than 0, got {chunk_size}")
    if chunk_overlap < 0:
        raise ChunkConfigError(
            f"chunk_overlap must be 0 or greater, got {chunk_overlap}"
        )
    if chunk_overlap >= chunk_size:
        raise ChunkConfigError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than "
            f"chunk_size ({chunk_size})"
        )
    return chunk_size, chunk_overlap


def is_valid_chunk_text(text: str | None) -> bool:
    """Return ``True`` when ``text`` is a usable, non-empty chunk."""
    return bool(text) and bool(text.strip()) and len(text.strip()) >= MIN_CHUNK_LENGTH


# ---------------------------------------------------------------------------
# Identifiers and files
# ---------------------------------------------------------------------------


def make_chunk_id(source: str, strategy: str, index: int, text: str) -> str:
    """Build a stable, unique chunk id.

    The id is deterministic: the same document, strategy, position and text
    always produce the same id. This makes re-runs easy to compare.
    """
    digest = hashlib.sha1(f"{source}|{strategy}|{index}|{text}".encode("utf-8"))
    safe_source = re.sub(r"[^A-Za-z0-9_.-]+", "_", source or "document")[:60]
    return f"{safe_source}::{strategy}::{index:04d}::{digest.hexdigest()[:10]}"


def ensure_directory(path: Path | str) -> Path:
    """Create ``path`` (and its parents) if needed and return it as a Path."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_jsonl(
    path: Path | str,
    records: Iterable[Mapping[str, Any]],
    *,
    append: bool = False,
) -> Path:
    """Write records to a JSONL file (one JSON object per line).

    Records are streamed one at a time, so a large chunk set is never held in
    memory. The data is written to a uniquely named temporary file in the same
    folder, flushed to disk and then moved into place, so a crash cannot leave
    a half-written output file and two runs cannot overwrite each other's
    temporary data.

    Args:
        path: Destination file path.
        records: Any iterable of JSON-serializable mappings.
        append: Add to the existing file instead of replacing it.

    Returns:
        The destination path.

    Raises:
        JSONSerializationError: If a record cannot be encoded as JSON.
        OSError: If the destination folder or file cannot be written.
    """
    destination = Path(path)
    ensure_directory(destination.parent)

    handle_fd, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=str(destination.parent),
    )
    temp_path = Path(temp_name)
    written = 0

    try:
        with os.fdopen(handle_fd, "w", encoding="utf-8", newline="\n") as handle:
            for index, record in enumerate(records):
                try:
                    line = json.dumps(record, ensure_ascii=False)
                except (TypeError, ValueError) as exc:
                    chunk_id = ""
                    if isinstance(record, Mapping):
                        chunk_id = f" (chunk_id={record.get('chunk_id')!r})"
                    raise JSONSerializationError(
                        f"Record {index}{chunk_id} is not JSON serializable: {exc}"
                    ) from exc
                handle.write(line)
                handle.write("\n")
                written += 1
            handle.flush()
            os.fsync(handle.fileno())

        if append and destination.exists():
            with destination.open("a", encoding="utf-8", newline="\n") as target:
                with temp_path.open("r", encoding="utf-8") as source:
                    shutil.copyfileobj(source, target)
        else:
            os.replace(temp_path, destination)
    finally:
        temp_path.unlink(missing_ok=True)

    logger.debug(
        "Wrote %d JSONL records (path=%s, append=%s)",
        written,
        destination,
        append,
    )
    return destination


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------


def chunk_lengths(chunks: Iterable[Any]) -> list[int]:
    """Return the text lengths of LangChain Documents or plain strings."""
    lengths: list[int] = []
    for chunk in chunks:
        text = getattr(chunk, "page_content", chunk)
        lengths.append(len(text or ""))
    return lengths


def length_stats(lengths: Sequence[int]) -> dict[str, float | int]:
    """Return count, min, max, average and total length for a list of lengths."""
    if not lengths:
        return {
            "count": 0,
            "min": 0,
            "max": 0,
            "average": 0.0,
            "total": 0,
        }
    return {
        "count": len(lengths),
        "min": min(lengths),
        "max": max(lengths),
        "average": round(sum(lengths) / len(lengths), 2),
        "total": sum(lengths),
    }


def utc_timestamp() -> str:
    """Return the current UTC time as an ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
