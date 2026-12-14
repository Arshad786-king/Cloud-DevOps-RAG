"""Five chunking strategies for the RAG ingestion pipeline.

Each strategy is a subclass of :class:`BaseChunker` and returns LangChain
``Document`` objects. The base class adds the same metadata to every chunk:

* original source metadata (``source``, ``source_path``, ``category``, ...)
* ``chunk_id``    - stable, unique id
* ``chunk_index`` - 0-based position inside the source document
* ``strategy``    - name of the strategy
* ``chunk_length`` - number of characters in the chunk

Strategies:
    fixed      - fixed character window with overlap
    recursive  - LangChain ``RecursiveCharacterTextSplitter``
    token      - fixed token window with overlap
    markdown   - LangChain ``MarkdownHeaderTextSplitter``
    semantic   - LangChain ``SemanticChunker`` with Gemini embeddings

Only ``semantic`` needs a Gemini API key. The other four work fully offline.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any, Sequence

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from src.common import (
    ChunkConfigError,
    PipelineError,
    clean_text,
    is_valid_chunk_text,
    make_chunk_id,
    validate_chunk_settings,
)
from src.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_SEMANTIC_THRESHOLD_AMOUNT,
    DEFAULT_SEMANTIC_THRESHOLD_TYPE,
    create_gemini_embeddings,
)

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


class BaseChunker(ABC):
    """Common behaviour for all chunking strategies.

    Args:
        chunk_size: Maximum chunk size (characters, tokens, or a cap for the
            semantic strategy).
        chunk_overlap: Overlap between neighbouring chunks. For the semantic
            strategy the overlap is used only when an oversized chunk must be
            split again.
    """

    name: str = "base"
    unit: str = "characters"

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        self.chunk_size, self.chunk_overlap = validate_chunk_settings(
            chunk_size, chunk_overlap
        )

    # -- public API --------------------------------------------------------

    def split_documents(self, documents: Sequence[Document]) -> list[Document]:
        """Split documents and attach ids, indexes and strategy metadata."""
        output: list[Document] = []

        for document in documents:
            text = clean_text(document.page_content)
            if not is_valid_chunk_text(text):
                continue

            source_metadata = dict(document.metadata)
            pieces = self.split_text(text, source_metadata)

            chunk_index = 0
            for piece in pieces:
                content = piece.page_content
                if not is_valid_chunk_text(content):
                    continue
                metadata = {**source_metadata, **piece.metadata}
                metadata["chunk_id"] = make_chunk_id(
                    str(metadata.get("source_path") or metadata.get("source") or "document"),
                    self.name,
                    chunk_index,
                    content,
                )
                metadata["chunk_index"] = chunk_index
                metadata["strategy"] = self.name
                metadata["chunk_length"] = len(content)
                output.append(Document(page_content=content, metadata=metadata))
                chunk_index += 1

        return output

    @abstractmethod
    def split_text(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Split one cleaned document text into chunk documents."""

    def describe(self) -> dict[str, Any]:
        """Return a short description of the strategy for reports."""
        return {
            "strategy": self.name,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "unit": self.unit,
        }

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _document(text: str, extra: dict[str, Any] | None = None) -> Document:
        return Document(page_content=text, metadata=dict(extra or {}))


class FixedSizeChunker(BaseChunker):
    """Split text into character windows of ``chunk_size`` with overlap.

    A window is shortened slightly when a line break, sentence end or space is
    found near its end, so words and code lines are broken less often.
    """

    name = "fixed"

    def split_text(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        chunks: list[Document] = []
        total = len(text)
        start = 0
        min_break = max(1, int(self.chunk_size * 0.6))

        while start < total:
            end = min(start + self.chunk_size, total)

            if end < total:
                window = text[start:end]
                for separator in ("\n\n", "\n", ". ", " "):
                    position = window.rfind(separator)
                    if position >= min_break:
                        end = start + position + len(separator)
                        break

            piece = text[start:end].strip("\n")
            if piece.strip():
                chunks.append(self._document(piece))

            if end >= total:
                break
            next_start = end - self.chunk_overlap
            start = next_start if next_start > start else end

        return chunks


class RecursiveChunker(BaseChunker):
    """Split text with LangChain ``RecursiveCharacterTextSplitter``.

    The splitter first tries paragraph breaks, then line breaks, sentence ends
    and spaces. It only cuts inside a word as a last resort.
    """

    name = "recursive"

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        separators: Sequence[str] | None = None,
    ) -> None:
        super().__init__(chunk_size, chunk_overlap)
        self.separators = list(
            separators
            or ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]
        )

    def split_text(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            add_start_index=True,
        )
        documents = splitter.create_documents(
            [text], metadatas=[dict(metadata or {})]
        )
        return [
            self._document(doc.page_content, doc.metadata) for doc in documents
        ]


class TokenChunker(BaseChunker):
    """Split text into fixed-size token windows with overlap.

    Tokenizer: a regular expression that treats every word and every single
    punctuation mark as one token (``\\w+|[^\\w\\s]``). This is deterministic
    and needs no extra dependency.

    Limitation: it is not the tokenizer of a specific LLM. Gemini and GPT
    tokenizers use sub-word units, so the real token count of a chunk is
    usually lower, but not identical. Use a smaller ``chunk_size`` than the
    model limit to stay safe.
    """

    name = "token"
    unit = "tokens"

    @staticmethod
    def token_spans(text: str) -> list[tuple[int, int]]:
        """Return the ``(start, end)`` character span of every token."""
        return [(match.start(), match.end()) for match in _TOKEN_RE.finditer(text)]

    def count_tokens(self, text: str) -> int:
        """Return the number of tokens in ``text``."""
        return len(self.token_spans(text))

    def split_text(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        spans = self.token_spans(text)
        if not spans:
            return []

        step = self.chunk_size - self.chunk_overlap
        chunks: list[Document] = []

        for start_index in range(0, len(spans), step):
            window = spans[start_index : start_index + self.chunk_size]
            if not window:
                break
            start = window[0][0]
            end = window[-1][1]
            piece = text[start:end]
            if piece.strip():
                chunks.append(self._document(piece))
            if start_index + self.chunk_size >= len(spans):
                break

        return chunks


class MarkdownChunker(BaseChunker):
    """Split Markdown by heading hierarchy with LangChain's splitter.

    Heading levels 1 to 4 are used. Headings are stored in the metadata as
    ``h1`` ... ``h4``, ``section_title`` (nearest heading) and
    ``heading_path`` (for example ``Docker > Images > Build an image``).
    Sections that are longer than ``chunk_size`` are split again with a
    recursive splitter, and keep their heading metadata.
    """

    name = "markdown"

    HEADERS_TO_SPLIT_ON: tuple[tuple[str, str], ...] = (
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
        ("####", "h4"),
    )

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        super().__init__(chunk_size, chunk_overlap)
        self._header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=list(self.HEADERS_TO_SPLIT_ON),
            strip_headers=False,
        )
        self._section_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def split_text(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        if not any(line.lstrip().startswith("#") for line in text.splitlines()):
            return RecursiveChunker(self.chunk_size, self.chunk_overlap).split_text(
                text, metadata
            )

        try:
            sections = self._header_splitter.split_text(text)
        except Exception as exc:  # defensive: keep the pipeline running
            raise PipelineError(f"Markdown splitting failed: {exc}") from exc

        chunks: list[Document] = []
        for section in sections:
            section_metadata = dict(section.metadata)
            heading_path = [
                str(section_metadata[level])
                for _, level in self.HEADERS_TO_SPLIT_ON
                if section_metadata.get(level)
            ]
            if heading_path:
                section_metadata["heading_path"] = " > ".join(heading_path)
                section_metadata["section_title"] = heading_path[-1]

            if len(section.page_content) <= self.chunk_size:
                chunks.append(
                    self._document(section.page_content, section_metadata)
                )
                continue

            for part in self._section_splitter.split_text(section.page_content):
                chunks.append(self._document(part, section_metadata))

        return chunks


class SemanticChunker(BaseChunker):
    """Split text at topic boundaries with LangChain ``SemanticChunker``.

    The splitter embeds sentences with Gemini and cuts where the embedding
    distance between neighbouring sentences crosses a threshold.

    ``chunk_size`` is a maximum cap: a semantic chunk that is still too long
    is split again with a recursive splitter.

    Args:
        embeddings: Pre-built LangChain embeddings object. Useful for tests
            and for other providers.
        breakpoint_threshold_type: ``"percentile"``, ``"standard_deviation"``
            or ``"interquartile"``.
        breakpoint_threshold_amount: Threshold value for the chosen type.
        api_key: Gemini API key. Defaults to ``GEMINI_API_KEY``.
        embed_batch_size: Texts per Gemini embedding request. Defaults to
            ``GEMINI_EMBED_BATCH_SIZE``, then 100.
        embed_batch_delay: Seconds between Gemini embedding requests.
            Defaults to ``GEMINI_EMBED_BATCH_DELAY``, then 1.0.
        max_retries: Attempts per batch for temporary rate-limit errors.
            Defaults to ``GEMINI_EMBED_MAX_RETRIES``, then 4.

    Raises:
        MissingAPIKeyError: At split time, if no API key and no ``embeddings``
            are given.
        QuotaExhaustedError: If the Gemini embedding quota is used up.
        RateLimitError: If every retry still hit a rate-limit error.
    """

    name = "semantic"
    unit = "characters (maximum)"

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
        embeddings: Any | None = None,
        breakpoint_threshold_type: str = DEFAULT_SEMANTIC_THRESHOLD_TYPE,
        breakpoint_threshold_amount: float = DEFAULT_SEMANTIC_THRESHOLD_AMOUNT,
        api_key: str | None = None,
        embed_batch_size: int | None = None,
        embed_batch_delay: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        super().__init__(chunk_size, chunk_overlap)
        self.embeddings = embeddings
        self.api_key = api_key
        self.breakpoint_threshold_type = breakpoint_threshold_type
        self.breakpoint_threshold_amount = breakpoint_threshold_amount
        self.embed_batch_size = embed_batch_size
        self.embed_batch_delay = embed_batch_delay
        self.max_retries = max_retries
        self._splitter: Any | None = None
        self._section_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def _build_langchain_chunker(self):
        # Build once: the embeddings object caches vectors, so reusing it
        # avoids repeated API calls for the same sentences in other documents.
        if self._splitter is not None:
            return self._splitter
        try:
            from langchain_experimental.text_splitter import (
                SemanticChunker as LangChainSemanticChunker,
            )
        except ImportError as exc:
            raise PipelineError(
                "Semantic chunking needs the langchain-experimental package. "
                "Run `pip install -r requirements.txt`, or use the offline "
                "strategies: fixed, recursive, token or markdown."
            ) from exc

        embeddings = self.embeddings or create_gemini_embeddings(
            api_key=self.api_key,
            batch_size=self.embed_batch_size,
            batch_delay=self.embed_batch_delay,
            max_retries=self.max_retries,
        )
        self._splitter = LangChainSemanticChunker(
            embeddings=embeddings,
            breakpoint_threshold_type=self.breakpoint_threshold_type,
            breakpoint_threshold_amount=self.breakpoint_threshold_amount,
            add_start_index=True,
        )
        return self._splitter

    def split_text(
        self,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        if len(text) <= self.chunk_size:
            return [self._document(text, metadata)]

        splitter = self._build_langchain_chunker()
        semantic_documents = splitter.create_documents(
            [text], metadatas=[dict(metadata or {})]
        )

        chunks: list[Document] = []
        for document in semantic_documents:
            content = document.page_content
            if not is_valid_chunk_text(content):
                continue
            if len(content) <= self.chunk_size:
                chunks.append(self._document(content, document.metadata))
                continue
            for part in self._section_splitter.split_text(content):
                chunks.append(self._document(part, document.metadata))
        return chunks


_CHUNKER_CLASSES: dict[str, type[BaseChunker]] = {
    "fixed": FixedSizeChunker,
    "recursive": RecursiveChunker,
    "token": TokenChunker,
    "markdown": MarkdownChunker,
    "semantic": SemanticChunker,
}


def get_chunker(
    strategy: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    **kwargs: Any,
) -> BaseChunker:
    """Build a chunker for ``strategy``.

    Args:
        strategy: One of ``fixed``, ``recursive``, ``token``, ``markdown``
            or ``semantic``.
        chunk_size: Maximum chunk size.
        chunk_overlap: Overlap between chunks.
        **kwargs: Extra arguments passed to the chunker (for example
            ``embeddings`` for the semantic strategy).

    Raises:
        ChunkConfigError: For an unknown strategy or invalid size settings.
    """
    chunker_class = _CHUNKER_CLASSES.get(strategy)
    if chunker_class is None:
        raise ChunkConfigError(
            f"Unknown strategy {strategy!r}. "
            f"Choose from: {', '.join(_CHUNKER_CLASSES)}"
        )
    return chunker_class(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, **kwargs
    )
