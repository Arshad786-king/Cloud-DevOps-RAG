"""Stage 2 indexing: JSONL chunks -> Gemini embeddings -> ChromaDB.

This module never changes the Week 1 chunks. It reads ``output/chunks.jsonl``,
checks every record, embeds the text once and stores the vector, the text and
the metadata in a local ChromaDB collection.

Re-indexing is incremental:

* a chunk whose ``chunk_id`` is already stored and whose text has not changed
  is not embedded again;
* a changed text gets a new vector;
* a chunk that disappeared from the JSONL file is removed from the index;
* a manifest file records the JSONL fingerprint, so a changed file is easy to
  see.

Typical use::

    from src.indexing import ChunkIndexer
    from src.config import create_gemini_embeddings

    indexer = ChunkIndexer(embeddings=create_gemini_embeddings())
    stats = indexer.build()
    print(stats.format_report())
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.common import (
    MissingAPIKeyError,
    PipelineError,
    QuotaExhaustedError,
    RateLimitError,
)
from src.config import (
    DEFAULT_COLLECTION,
    INDEX_DIR,
    DEFAULT_OUTPUT_FILE,
)

MANIFEST_NAME = "manifest.json"
"""Name of the small JSON file that describes the last indexing run."""

REQUIRED_CHUNK_FIELDS = ("chunk_id", "text", "source")
"""A JSONL record without one of these fields is not usable."""

_TEXT_METADATA_KEYS = (
    "source",
    "source_path",
    "file_type",
    "category",
    "strategy",
    "heading_path",
    "section_title",
    "title",
    "h1",
    "h2",
    "h3",
    "h4",
)
_INT_METADATA_KEYS = ("chunk_index", "chunk_length", "page")

UPSERT_BATCH_SIZE = 100
"""Records per ChromaDB write. Keeps each call small and easy to retry."""


class Stage2Error(PipelineError):
    """Base class for Stage 2 problems that the user must see."""


class ChunksFileError(Stage2Error):
    """Raised when the chunks JSONL file is missing, empty or unusable."""


class EmbeddingMismatchError(Stage2Error):
    """Raised when the embedding provider returns an unexpected result."""


def sha256_text(text: str) -> str:
    """Return a short, stable fingerprint of a chunk text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _field(record: Mapping[str, Any], key: str) -> Any:
    """Read a field from the record, or from its nested ``metadata``."""
    value = record.get(key)
    if value in (None, ""):
        nested = record.get("metadata")
        if isinstance(nested, Mapping):
            value = nested.get(key)
    return value


def _normalize_record(record: Mapping[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {
        "chunk_id": str(_field(record, "chunk_id")).strip(),
        "text": str(_field(record, "text")),
        "source": str(_field(record, "source")).strip(),
    }
    for key in _TEXT_METADATA_KEYS:
        if key in normalized:
            continue
        value = _field(record, key)
        if isinstance(value, str) and value.strip():
            normalized[key] = value.strip()
    for key in _INT_METADATA_KEYS:
        value = _field(record, key)
        if isinstance(value, bool) or not isinstance(value, int):
            continue
        normalized[key] = value
    if "chunk_length" not in normalized:
        normalized["chunk_length"] = len(normalized["text"])
    if "chunk_index" not in normalized:
        normalized["chunk_index"] = 0
    return normalized


def _record_problem(record: Mapping[str, Any]) -> str | None:
    for key in REQUIRED_CHUNK_FIELDS:
        value = _field(record, key)
        if not isinstance(value, str) or not value.strip():
            return f"missing or empty field '{key}'"
    return None


@dataclass
class ChunkFile:
    """A validated chunks JSONL file."""

    path: Path
    records: list[dict[str, Any]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    sha256: str = ""
    strategy_counts: dict[str, int] = field(default_factory=dict)

    @property
    def count(self) -> int:
        return len(self.records)

    def fingerprint(self) -> str:
        """Return a short fingerprint of the file content."""
        return self.sha256[:16]


def read_chunks(path: Path | str = DEFAULT_OUTPUT_FILE) -> ChunkFile:
    """Read and validate ``output/chunks.jsonl``.

    A bad line never stops the read: it is collected in ``problems`` and
    skipped. The function raises only when the file itself is unusable.

    Args:
        path: JSONL file written by the Week 1 pipeline.

    Returns:
        A :class:`ChunkFile` with the valid records, the file fingerprint and
        a list of problems.

    Raises:
        ChunksFileError: If the file is missing, empty, or holds no valid
            chunk. The message says what to do next.
    """
    chunks_path = Path(path)
    if not chunks_path.exists():
        raise ChunksFileError(
            f"Chunks file not found: {chunks_path}. "
            "Run the Week 1 ingestion first, for example: "
            "`python rag_cli.py --strategy markdown --chunk-size 1000`. "
            "This tool does not create chunks on its own."
        )
    if chunks_path.is_dir():
        raise ChunksFileError(f"Expected a JSONL file, got a directory: {chunks_path}")

    raw = chunks_path.read_bytes()
    if not raw.strip():
        raise ChunksFileError(
            f"Chunks file is empty: {chunks_path}. "
            "Run the Week 1 ingestion again, then retry indexing."
        )

    result = ChunkFile(path=chunks_path, sha256=hashlib.sha256(raw).hexdigest())
    seen: dict[str, int] = {}

    for line_number, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            result.problems.append(f"line {line_number}: not valid JSON ({exc.msg})")
            continue
        if not isinstance(record, Mapping):
            result.problems.append(f"line {line_number}: not a JSON object")
            continue

        problem = _record_problem(record)
        if problem:
            result.problems.append(f"line {line_number}: {problem}")
            continue

        normalized = _normalize_record(record)
        chunk_id = normalized["chunk_id"]
        if chunk_id in seen:
            result.problems.append(
                f"line {line_number}: duplicate chunk_id {chunk_id!r} "
                f"(first seen on line {seen[chunk_id]})"
            )
            continue
        seen[chunk_id] = line_number
        result.records.append(normalized)

    if not result.records:
        details = "; ".join(result.problems[:3]) or "no JSON lines found"
        raise ChunksFileError(
            f"No valid chunks in {chunks_path} ({details}). "
            "Check the file, or run the Week 1 ingestion again."
        )

    for record in result.records:
        strategy = str(record.get("strategy") or "unknown")
        result.strategy_counts[strategy] = result.strategy_counts.get(strategy, 0) + 1
    return result


def chroma_metadata(record: Mapping[str, Any]) -> dict[str, Any]:
    """Build flat ChromaDB metadata from one chunk record.

    ChromaDB accepts only strings, numbers and booleans, so empty values and
    nested objects are dropped. ``text_hash`` makes change detection possible.
    """
    metadata: dict[str, Any] = {}
    chunk_id = record.get("chunk_id")
    if isinstance(chunk_id, str) and chunk_id:
        metadata["chunk_id"] = chunk_id
    for key in _TEXT_METADATA_KEYS:
        value = record.get(key)
        if isinstance(value, str) and value:
            metadata[key] = value
    for key in _INT_METADATA_KEYS:
        value = record.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            metadata[key] = value
    metadata["text_hash"] = sha256_text(str(record.get("text") or ""))
    return metadata


@dataclass
class IndexStats:
    """Result of one indexing run, ready to print."""

    chunks_file: str
    index_dir: str
    collection: str
    chunks_in_file: int = 0
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    indexed_total: int = 0
    up_to_date: bool = False
    duration_seconds: float = 0.0
    records: list[dict[str, Any]] = field(default_factory=list, repr=False)
    problems: list[str] = field(default_factory=list)
    error: str | None = None
    hint: str | None = None

    def format_report(self) -> str:
        lines = [
            "Index summary",
            "-----------------",
            f"Chunks file     : {self.chunks_file}",
            f"Index directory : {self.index_dir}",
            f"Collection      : {self.collection}",
            f"Chunks in file  : {self.chunks_in_file}",
            f"Added           : {self.added}",
            f"Updated         : {self.updated}",
            f"Unchanged       : {self.unchanged}",
            f"Removed         : {self.removed}",
            f"Chunks in index : {self.indexed_total}",
            f"Duration        : {self.duration_seconds:.2f}s",
        ]
        if self.up_to_date:
            lines.append("Status          : already up to date (no embedding call)")
        if self.problems:
            lines.append(f"Invalid lines   : {len(self.problems)} (skipped)")
            lines.extend(f"  - {problem}" for problem in self.problems[:10])
        if self.error:
            lines.append(f"Error           : {self.error}")
        if self.hint:
            lines.append(f"What to do next : {self.hint}")
        return "\n".join(lines)


def _import_chromadb():
    try:
        import chromadb  # noqa: F401
    except ImportError as exc:  # pragma: no cover - environment problem
        raise Stage2Error(
            "ChromaDB is not installed. Run "
            "`python -m pip install -r requirements.txt` and try again."
        ) from exc
    return chromadb


def open_collection(
    index_dir: Path | str = INDEX_DIR,
    collection_name: str = DEFAULT_COLLECTION,
):
    """Open (or create) the local ChromaDB collection.

    ChromaDB is imported here so that Week 1 code and its tests keep working
    when ChromaDB is not installed.
    """
    chromadb = _import_chromadb()
    directory = Path(index_dir)
    directory.mkdir(parents=True, exist_ok=True)
    client = _client(chromadb, directory)
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )


def _client(chromadb, directory: Path):
    """Create a local ChromaDB client with usage analytics switched off."""
    try:
        settings = chromadb.Settings(anonymized_telemetry=False)
        return chromadb.PersistentClient(path=str(directory), settings=settings)
    except Exception:  # pragma: no cover - older ChromaDB builds
        return chromadb.PersistentClient(path=str(directory))


def index_status(
    index_dir: Path | str = INDEX_DIR,
    collection_name: str = DEFAULT_COLLECTION,
) -> dict[str, Any]:
    """Return the current index size and the last manifest, without writing.

    This never creates the index directory and never calls an API.
    """
    directory = Path(index_dir)
    manifest_path = directory / MANIFEST_NAME
    manifest: dict[str, Any] | None = None
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = None

    count = 0
    if directory.exists():
        try:
            count = open_collection(directory, collection_name).count()
        except Exception:  # a broken index must not crash the status line
            count = 0

    return {
        "index_dir": str(directory),
        "collection": collection_name,
        "count": count,
        "exists": count > 0,
        "manifest": manifest,
    }


class ChunkIndexer:
    """Build and update the ChromaDB index from the Week 1 JSONL file.

    Args:
        embeddings: LangChain embeddings object. Defaults to the paced Gemini
            embeddings from ``src.config.create_gemini_embeddings``. Tests pass
            a fake object.
        chunks_path: JSONL file written by Week 1.
        index_dir: Local folder for ChromaDB.
        collection_name: ChromaDB collection name.

    Raises:
        ChunksFileError: If the chunks file is missing or holds no valid chunk.
    """

    def __init__(
        self,
        embeddings=None,
        chunks_path: Path | str = DEFAULT_OUTPUT_FILE,
        index_dir: Path | str = INDEX_DIR,
        collection_name: str = DEFAULT_COLLECTION,
    ) -> None:
        self.embeddings = embeddings
        self.chunks_path = Path(chunks_path)
        self.index_dir = Path(index_dir)
        self.collection_name = collection_name

    # -- helpers -----------------------------------------------------------

    def _embeddings(self):
        if self.embeddings is None:
            from src.config import create_gemini_embeddings

            self.embeddings = create_gemini_embeddings()
        return self.embeddings

    def _existing_hashes(self, collection) -> dict[str, str]:
        """Return ``{chunk_id: text_hash}`` for every stored chunk."""
        existing: dict[str, str] = {}
        offset = 0
        page_size = 500
        while True:
            page = collection.get(
                include=["metadatas"],
                limit=page_size,
                offset=offset,
            )
            ids = page.get("ids") or []
            metadatas = page.get("metadatas") or []
            for position, chunk_id in enumerate(ids):
                metadata = metadatas[position] if position < len(metadatas) else None
                hash_value = ""
                if isinstance(metadata, Mapping):
                    hash_value = str(metadata.get("text_hash") or "")
                existing[str(chunk_id)] = hash_value
            if len(ids) < page_size:
                return existing
            offset += page_size

    def _write_manifest(self, chunks: ChunkFile, count: int) -> None:
        manifest = {
            "stage": 2,
            "chunks_file": str(self.chunks_path),
            "chunks_sha256": chunks.sha256,
            "chunks_count": chunks.count,
            "collection": self.collection_name,
            "indexed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "embedding_model": str(
                getattr(self._embeddings(), "model", None)
                or "unknown (custom embeddings object)"
            ),
            "stored_chunks": count,
        }
        self.index_dir.mkdir(parents=True, exist_ok=True)
        path = self.index_dir / MANIFEST_NAME
        path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # -- public API --------------------------------------------------------

    def build(self, rebuild: bool = False, force: bool = False) -> IndexStats:
        """Create or update the index.

        Args:
            rebuild: Delete the collection first and embed every chunk again.
            force: Embed every chunk again, but keep the same collection.

        Returns:
            An :class:`IndexStats`. A quota or rate-limit problem is reported
            in ``error`` and ``hint``; in that case the stored index is left
            as it was.
        """
        started = time.perf_counter()
        stats = IndexStats(
            chunks_file=str(self.chunks_path),
            index_dir=str(self.index_dir),
            collection=self.collection_name,
        )

        chunks = read_chunks(self.chunks_path)
        stats.chunks_in_file = chunks.count
        stats.problems = list(chunks.problems)
        stats.records = chunks.records

        _import_chromadb()

        if rebuild:
            self._drop_collection()

        collection = open_collection(self.index_dir, self.collection_name)
        existing = self._existing_hashes(collection)

        file_ids = {record["chunk_id"] for record in chunks.records}
        pending: list[dict[str, Any]] = []
        unchanged = 0
        for record in chunks.records:
            stored_hash = existing.get(record["chunk_id"])
            if not force and stored_hash == sha256_text(record["text"]):
                unchanged += 1
            else:
                pending.append(record)
        removed_ids = sorted(set(existing) - file_ids)

        stats.unchanged = unchanged
        stats.removed = len(removed_ids)

        if not pending and not removed_ids:
            stats.indexed_total = collection.count()
            stats.up_to_date = True
            stats.duration_seconds = time.perf_counter() - started
            self._write_manifest(chunks, stats.indexed_total)
            return stats

        if pending:
            try:
                vectors = self._embeddings().embed_documents(
                    [record["text"] for record in pending]
                )
            except QuotaExhaustedError as exc:
                stats.error = str(exc)
                stats.hint = (
                    "The index was not changed. Wait for the quota to reset, or "
                    "use an API key with billing enabled, then run "
                    "`python indexing.py` again."
                )
                stats.duration_seconds = time.perf_counter() - started
                return stats
            except RateLimitError as exc:
                stats.error = str(exc)
                stats.hint = (
                    "The index was not changed. Wait a minute and retry, or "
                    "lower GEMINI_EMBED_BATCH_SIZE in .env."
                )
                stats.duration_seconds = time.perf_counter() - started
                return stats
            except MissingAPIKeyError as exc:
                stats.error = str(exc)
                stats.hint = "Set GEMINI_API_KEY in your .env file."
                stats.duration_seconds = time.perf_counter() - started
                return stats

            self._check_vectors(vectors, len(pending))
            self._write_records(collection, pending, vectors)

        if removed_ids:
            collection.delete(ids=removed_ids)

        stats.added = sum(1 for record in pending if record["chunk_id"] not in existing)
        stats.updated = len(pending) - stats.added
        stats.indexed_total = collection.count()
        stats.duration_seconds = time.perf_counter() - started
        self._write_manifest(chunks, stats.indexed_total)
        return stats

    # -- internals ---------------------------------------------------------

    def _drop_collection(self) -> None:
        chromadb = _import_chromadb()
        self.index_dir.mkdir(parents=True, exist_ok=True)
        client = _client(chromadb, self.index_dir)
        try:
            client.delete_collection(self.collection_name)
        except Exception:
            pass  # nothing to delete on the first run

    @staticmethod
    def _check_vectors(vectors: Sequence[Sequence[float]], expected: int) -> None:
        """Refuse to store made-up or partial vectors."""
        if not isinstance(vectors, Sequence) or len(vectors) != expected:
            raise EmbeddingMismatchError(
                f"The embedding provider returned {len(vectors) if hasattr(vectors, '__len__') else 'no'} "
                f"vectors for {expected} chunks. Nothing was stored. "
                "Check the embedding model and the API key."
            )
        dimension = len(vectors[0]) if vectors else 0
        if dimension == 0:
            raise EmbeddingMismatchError(
                "The embedding provider returned empty vectors. Nothing was stored."
            )
        for position, vector in enumerate(vectors):
            if not isinstance(vector, Sequence) or len(vector) != dimension:
                raise EmbeddingMismatchError(
                    f"Vector {position} has an unexpected shape. Nothing was stored."
                )
            if not all(isinstance(value, (int, float)) for value in vector):
                raise EmbeddingMismatchError(
                    f"Vector {position} holds non-numeric values. Nothing was stored."
                )

    def _write_records(self, collection, records, vectors) -> None:
        for start in range(0, len(records), UPSERT_BATCH_SIZE):
            batch = records[start : start + UPSERT_BATCH_SIZE]
            batch_vectors = vectors[start : start + UPSERT_BATCH_SIZE]
            collection.upsert(
                ids=[record["chunk_id"] for record in batch],
                documents=[record["text"] for record in batch],
                metadatas=[chroma_metadata(record) for record in batch],
                embeddings=[list(vector) for vector in batch_vectors],
            )


def build_index(
    chunks_path: Path | str = DEFAULT_OUTPUT_FILE,
    index_dir: Path | str = INDEX_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    *,
    embeddings=None,
    rebuild: bool = False,
    force: bool = False,
) -> IndexStats:
    """One-call helper used by ``indexing.py`` and by tests."""
    indexer = ChunkIndexer(
        embeddings=embeddings,
        chunks_path=chunks_path,
        index_dir=index_dir,
        collection_name=collection_name,
    )
    return indexer.build(rebuild=rebuild, force=force)


__all__ = [
    "ChunkFile",
    "ChunkIndexer",
    "ChunksFileError",
    "EmbeddingMismatchError",
    "IndexStats",
    "MANIFEST_NAME",
    "Stage2Error",
    "build_index",
    "chroma_metadata",
    "index_status",
    "open_collection",
    "read_chunks",
    "sha256_text",
]
