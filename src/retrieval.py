"""Stage 2 retrieval: turn a question into the most relevant chunks.

The question is embedded with the same model that embedded the chunks.
ChromaDB then compares the question vector with the stored vectors and returns
the closest chunks. A cosine score of 1.0 means "very similar"; 0.0 means
"unrelated".

No answer is generated here. This module only finds evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.common import MissingAPIKeyError, PipelineError
from src.config import (
    DEFAULT_COLLECTION,
    INDEX_DIR,
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    MAX_QUESTION_LENGTH,
)
from src.indexing import open_collection


class RetrievalError(PipelineError):
    """Raised when a search cannot run at all."""


@dataclass(frozen=True)
class RetrievedChunk:
    """One stored chunk that matched the question."""

    chunk_id: str
    text: str
    source: str
    source_path: str
    heading_path: str
    category: str
    score: float
    distance: float
    chunk_index: int | None = None
    strategy: str | None = None
    page: int | None = None

    @property
    def citation(self) -> str:
        """Short human-readable source, such as ``docker.md - Docker > Images``."""
        if self.heading_path:
            return f"{self.source} ({self.heading_path})"
        return self.source

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "score": round(self.score, 4),
            "distance": round(self.distance, 4),
            "source": self.source,
            "source_path": self.source_path,
            "heading_path": self.heading_path,
            "category": self.category,
            "chunk_index": self.chunk_index,
            "strategy": self.strategy,
            "page": self.page,
        }


@dataclass
class RetrievalResult:
    """Outcome of one search, including the reason when nothing is usable."""

    question: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    reason: str | None = None
    min_score: float = DEFAULT_MIN_SCORE
    top_k: int = DEFAULT_TOP_K
    category: str | None = None
    candidates_seen: int = 0
    best_score: float | None = None

    @property
    def has_context(self) -> bool:
        return bool(self.chunks)

    @property
    def citations(self) -> list[str]:
        return [chunk.citation for chunk in self.chunks]


def validate_question(question: str) -> str:
    """Check and clean a user question.

    Raises:
        ValueError: If the question is empty, not text, too long or a single
            punctuation mark.
    """
    if not isinstance(question, str):
        raise ValueError("The question must be text.")
    cleaned = " ".join(question.split())
    if not cleaned:
        raise ValueError("The question is empty. Type a Cloud or DevOps question.")
    if len(cleaned) > MAX_QUESTION_LENGTH:
        raise ValueError(
            f"The question is too long ({len(cleaned)} characters). "
            f"Keep it under {MAX_QUESTION_LENGTH} characters."
        )
    if not any(character.isalnum() for character in cleaned):
        raise ValueError("The question must contain words, not only symbols.")
    return cleaned


def _to_chunk(
    metadata: Mapping[str, Any],
    text: str,
    distance: float,
    chunk_id: str = "",
) -> RetrievedChunk:
    def text_value(key: str) -> str:
        value = metadata.get(key)
        return str(value) if value not in (None, "") else ""

    def int_value(key: str) -> int | None:
        value = metadata.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        return value

    return RetrievedChunk(
        chunk_id=str(metadata.get("chunk_id") or chunk_id or ""),
        text=text,
        source=text_value("source"),
        source_path=text_value("source_path"),
        heading_path=text_value("heading_path"),
        category=text_value("category"),
        score=round(1.0 - float(distance), 4),
        distance=round(float(distance), 4),
        chunk_index=int_value("chunk_index"),
        strategy=text_value("strategy") or None,
        page=int_value("page"),
    )


class Retriever:
    """Search the local ChromaDB index.

    Args:
        embeddings: LangChain embeddings object. Defaults to the same paced
            Gemini embeddings that Stage 2 indexing uses.
        index_dir: Folder of the ChromaDB index.
        collection_name: ChromaDB collection name.
        min_score: Minimum cosine similarity for a chunk to count as evidence.

    Example:
        >>> retriever = Retriever()
        >>> result = retriever.search("What is AWS EC2?", top_k=4)
        >>> [chunk.citation for chunk in result.chunks]
    """

    def __init__(
        self,
        embeddings=None,
        index_dir: Path | str = INDEX_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> None:
        self.embeddings = embeddings
        self.index_dir = Path(index_dir)
        self.collection_name = collection_name
        self.min_score = min_score

    def _embeddings(self):
        if self.embeddings is None:
            from src.config import create_gemini_embeddings

            self.embeddings = create_gemini_embeddings()
        return self.embeddings

    def _collection(self):
        if not self.index_dir.exists():
            raise RetrievalError(
                "No index found. Run `python indexing.py` first to build the "
                f"vector index in {self.index_dir}."
            )
        return open_collection(self.index_dir, self.collection_name)

    def search(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        min_score: float | None = None,
        category: str | None = None,
    ) -> RetrievalResult:
        """Find the chunks that best match ``question``.

        Args:
            question: The user question in natural language.
            top_k: Number of chunks to return (1 to 20).
            min_score: Minimum cosine similarity. ``None`` uses the value from
                the constructor.
            category: Optional metadata filter, for example ``cloud`` or
                ``devops``.

        Returns:
            A :class:`RetrievalResult`. When no chunk is good enough, the list
            is empty and ``reason`` explains why.

        Raises:
            ValueError: For an invalid question, ``top_k`` or score.
            RetrievalError: If the index is missing or the search fails.
        """
        cleaned = validate_question(question)
        if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 20:
            raise ValueError("top_k must be a whole number from 1 to 20.")
        threshold = self.min_score if min_score is None else float(min_score)
        if not -1.0 <= threshold <= 1.0:
            raise ValueError("min_score must be between -1.0 and 1.0.")
        if category is not None:
            category = category.strip()
            if not category:
                category = None

        result = RetrievalResult(
            question=cleaned,
            min_score=threshold,
            top_k=top_k,
            category=category,
        )

        collection = self._collection()
        total = collection.count()
        if total == 0:
            result.reason = (
                "The vector index is empty. Run `python indexing.py` to build it."
            )
            return result

        try:
            vector = self._embeddings().embed_query(cleaned)
        except MissingAPIKeyError:
            raise
        except Exception as exc:
            raise RetrievalError(f"Could not embed the question: {exc}") from exc

        where = {"category": category} if category else None
        candidates = min(max(top_k * 4, top_k), total)
        try:
            response = collection.query(
                query_embeddings=[list(vector)],
                n_results=candidates,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise RetrievalError(f"The vector search failed: {exc}") from exc

        documents = (response.get("documents") or [[]])[0]
        metadatas = (response.get("metadatas") or [[]])[0]
        distances = (response.get("distances") or [[]])[0]
        ids = (response.get("ids") or [[]])[0]
        result.candidates_seen = len(documents)

        collected: list[RetrievedChunk] = []
        for position, text in enumerate(documents):
            metadata = metadatas[position] if position < len(metadatas) else {}
            distance = distances[position] if position < len(distances) else 2.0
            row_id = str(ids[position]) if position < len(ids) else f"row-{position}"
            if not isinstance(metadata, Mapping):
                metadata = {}
            collected.append(
                _to_chunk(metadata, str(text or ""), float(distance), row_id)
            )

        if not collected:
            if category:
                result.reason = (
                    f"No chunks with category '{category}' are in the index. "
                    "Index the documents again, or try another category."
                )
            else:
                result.reason = "The search returned no chunks."
            return result

        result.best_score = max(chunk.score for chunk in collected)
        good = [chunk for chunk in collected if chunk.score >= threshold][:top_k]
        if not good:
            result.reason = (
                "No chunk was close enough to the question. "
                f"Best score {result.best_score:.2f} is below the minimum "
                f"{threshold:.2f}. Try a more specific question, or lower "
                "the minimum score with --min-score."
            )
            return result

        result.chunks = good
        return result


def format_sources(chunks: Sequence[RetrievedChunk]) -> str:
    """Return the source list shown after an answer."""
    if not chunks:
        return "Sources: (none)"
    lines = ["Sources:"]
    for number, chunk in enumerate(chunks, 1):
        page = f", page {chunk.page}" if chunk.page else ""
        lines.append(
            f"  [{number}] {chunk.source} ({chunk.heading_path or 'no heading'})"
            f"{page}  score {chunk.score:.2f}"
        )
    return "\n".join(lines)


def format_chunks(chunks: Sequence[RetrievedChunk], preview_chars: int = 180) -> str:
    """Return a short list of the retrieved chunks for the terminal."""
    if not chunks:
        return "Retrieved chunks: none"
    lines = ["Retrieved chunks:"]
    for number, chunk in enumerate(chunks, 1):
        preview = " ".join(chunk.text.split())
        if len(preview) > preview_chars:
            preview = preview[: preview_chars - 3].rstrip() + "..."
        lines.append(
            f"  [{number}] {chunk.source} | {chunk.heading_path or 'no heading'} "
            f"| score {chunk.score:.2f}"
        )
        lines.append(f"      {preview}")
    return "\n".join(lines)


__all__ = [
    "RetrievalError",
    "RetrievalResult",
    "RetrievedChunk",
    "Retriever",
    "format_chunks",
    "format_sources",
    "validate_question",
]
