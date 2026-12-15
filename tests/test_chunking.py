"""Tests for the five chunking strategies and text cleaning."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
from langchain_core.documents import Document

from src import chunking as chunking_module
from src.chunking import (
    FixedSizeChunker,
    MarkdownChunker,
    RecursiveChunker,
    SemanticChunker,
    TokenChunker,
    get_chunker,
)
from src.common import ChunkConfigError, MissingAPIKeyError, clean_text, make_chunk_id

SAMPLE_TEXT = (
    "# Linux Basics\n\n"
    "Linux is the base of most cloud servers.\n\n"
    "## Files\n\n"
    "Use ls to list files and cat to read them.\n\n"
    "## Processes\n\n"
    "Use ps to list processes and kill to stop one.\n"
)


def make_document(text: str = SAMPLE_TEXT) -> Document:
    return Document(
        page_content=text,
        metadata={
            "source": "linux_commands.md",
            "source_path": "devops/linux_commands.md",
            "file_type": "markdown",
            "category": "devops",
        },
    )


# -- text cleaning ---------------------------------------------------------


def test_clean_text_collapses_blank_lines_and_trailing_spaces() -> None:
    raw = "line one   \n\n\n\nline two\t\n\n"
    cleaned = clean_text(raw)
    assert cleaned == "line one\n\nline two"


def test_clean_text_preserves_code_indentation() -> None:
    raw = "Example:\n\n```bash\nif [ -f file ]; then\n    echo \"found\"\nfi\n```\n"
    cleaned = clean_text(raw)
    assert "    echo \"found\"" in cleaned
    assert "```bash" in cleaned


def test_clean_text_handles_empty_input() -> None:
    assert clean_text("") == ""
    assert clean_text(None) == ""
    assert clean_text("   \n\t\n") == ""


# -- fixed -----------------------------------------------------------------


def test_fixed_chunking_respects_size_and_overlap() -> None:
    chunker = FixedSizeChunker(chunk_size=60, chunk_overlap=10)
    chunks = chunker.split_documents([make_document()])

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 60 for chunk in chunks)
    assert len({chunk.metadata["chunk_id"] for chunk in chunks}) == len(chunks)
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))


def test_fixed_chunking_preserves_metadata() -> None:
    chunks = FixedSizeChunker(chunk_size=80, chunk_overlap=0).split_documents(
        [make_document()]
    )
    metadata = chunks[0].metadata
    assert metadata["source"] == "linux_commands.md"
    assert metadata["source_path"] == "devops/linux_commands.md"
    assert metadata["category"] == "devops"
    assert metadata["file_type"] == "markdown"
    assert metadata["strategy"] == "fixed"


# -- recursive -------------------------------------------------------------


def test_recursive_chunking_respects_size() -> None:
    chunker = RecursiveChunker(chunk_size=80, chunk_overlap=10)
    chunks = chunker.split_documents([make_document()])

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 80 for chunk in chunks)
    assert all(chunk.metadata["strategy"] == "recursive" for chunk in chunks)


def test_recursive_chunking_keeps_all_text() -> None:
    chunker = RecursiveChunker(chunk_size=200, chunk_overlap=0)
    chunks = chunker.split_documents([make_document()])
    assert "Processes" in "".join(chunk.page_content for chunk in chunks)


def test_empty_document_produces_no_chunks() -> None:
    chunks = RecursiveChunker(chunk_size=100, chunk_overlap=10).split_documents(
        [Document(page_content="  \n\n  ", metadata={"source": "empty.md"})]
    )
    assert chunks == []


# -- token -----------------------------------------------------------------


def test_token_chunking_counts_tokens() -> None:
    chunker = TokenChunker(chunk_size=20, chunk_overlap=5)
    chunks = chunker.split_documents([make_document()])

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunker.count_tokens(chunk.page_content) <= 20
    assert all(chunk.metadata["strategy"] == "token" for chunk in chunks)


def test_token_chunker_counts_commands_as_tokens() -> None:
    chunker = TokenChunker(chunk_size=10, chunk_overlap=0)
    # docker run - d - p 8080 : 80 nginx
    assert chunker.count_tokens("docker run -d -p 8080:80 nginx") == 10


# -- markdown --------------------------------------------------------------


def test_markdown_chunking_stores_headings() -> None:
    chunker = MarkdownChunker(chunk_size=200, chunk_overlap=0)
    chunks = chunker.split_documents([make_document()])

    assert len(chunks) >= 3
    headings = {chunk.metadata.get("h2") for chunk in chunks}
    assert "Files" in headings
    assert "Processes" in headings
    files_chunk = next(c for c in chunks if c.metadata.get("h2") == "Files")
    assert files_chunk.metadata["h1"] == "Linux Basics"
    assert files_chunk.metadata["heading_path"] == "Linux Basics > Files"
    assert files_chunk.metadata["section_title"] == "Files"


def test_markdown_chunking_without_headings_falls_back() -> None:
    document = Document(
        page_content="Plain text without any heading.\n\nSecond paragraph here.",
        metadata={"source": "plain.md", "category": "devops"},
    )
    chunks = MarkdownChunker(chunk_size=200, chunk_overlap=0).split_documents([document])
    assert len(chunks) == 1
    assert chunks[0].metadata["strategy"] == "markdown"


def test_markdown_large_section_is_split() -> None:
    text = "## Long section\n\n" + ("word " * 200).strip() + "\n"
    chunks = MarkdownChunker(chunk_size=100, chunk_overlap=20).split_documents(
        [make_document(text)]
    )
    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 100 for chunk in chunks)
    assert all(chunk.metadata["h2"] == "Long section" for chunk in chunks)


# -- semantic --------------------------------------------------------------


def test_semantic_chunking_with_mock_embeddings(
    fake_embeddings, semantic_text: str
) -> None:
    chunker = SemanticChunker(
        chunk_size=150,
        chunk_overlap=20,
        embeddings=fake_embeddings,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=90.0,
    )
    document = Document(
        page_content=semantic_text,
        metadata={"source": "topics.md", "category": "devops"},
    )
    chunks = chunker.split_documents([document])

    assert len(chunks) >= 2
    combined = " ".join(chunk.page_content for chunk in chunks)
    assert "Docker builds images" in combined
    assert "Git records commits" in combined
    assert all(chunk.metadata["strategy"] == "semantic" for chunk in chunks)
    assert all(chunk.metadata["source"] == "topics.md" for chunk in chunks)


def test_semantic_chunking_without_api_key_raises(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    chunker = SemanticChunker(chunk_size=100, chunk_overlap=10)
    document = Document(page_content="Text long enough. " * 20, metadata={})
    with pytest.raises(MissingAPIKeyError):
        chunker.split_documents([document])


def test_semantic_chunking_is_optional_for_offline_strategies() -> None:
    # The offline strategies must not need an API key.
    document = make_document()
    for strategy in ("fixed", "recursive", "token", "markdown"):
        chunks = get_chunker(strategy, 120, 20).split_documents([document])
        assert chunks


# -- validation ------------------------------------------------------------


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (-10, 0), (100, -1), (100, 100), (100, 150)],
)
def test_invalid_chunk_settings_raise(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ChunkConfigError):
        FixedSizeChunker(chunk_size=chunk_size, chunk_overlap=overlap)


def test_unknown_strategy_raises() -> None:
    with pytest.raises(ChunkConfigError):
        get_chunker("magic", 100, 10)


def test_chunk_ids_are_stable_and_unique() -> None:
    first = make_chunk_id("docker.md", "fixed", 0, "hello")
    second = make_chunk_id("docker.md", "fixed", 0, "hello")
    other = make_chunk_id("docker.md", "fixed", 1, "hello")
    assert first == second
    assert first != other


def test_chunks_store_chunk_length_and_index() -> None:
    chunks = FixedSizeChunker(chunk_size=70, chunk_overlap=0).split_documents(
        [make_document()]
    )
    for chunk in chunks:
        assert chunk.metadata["chunk_length"] == len(chunk.page_content)
        assert isinstance(chunk.metadata["chunk_index"], int)


# -- tokenizer selection ----------------------------------------------------


def test_regex_tokenizer_is_the_default_and_reported() -> None:
    chunker = TokenChunker(chunk_size=20, chunk_overlap=5)
    chunks = chunker.split_documents([make_document()])

    assert chunker.tokenizer_name == "regex"
    assert chunker.describe()["tokenizer"] == "regex"
    assert "model tokens are usually fewer" in chunker.describe()["tokenizer_note"]
    assert all(chunk.metadata["tokenizer"] == "regex" for chunk in chunks)


def test_auto_tokenizer_falls_back_when_tiktoken_is_missing(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "tiktoken", None)

    chunker = TokenChunker(chunk_size=20, chunk_overlap=5, tokenizer="auto")

    assert chunker.tokenizer_name == "regex"
    assert chunker.count_tokens("docker run -d nginx") == 5


def test_explicit_tiktoken_without_package_raises(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "tiktoken", None)

    with pytest.raises(ChunkConfigError, match="tiktoken package"):
        TokenChunker(chunk_size=10, chunk_overlap=0, tokenizer="tiktoken")


def test_unknown_tokenizer_raises() -> None:
    with pytest.raises(ChunkConfigError, match="Unknown tokenizer"):
        TokenChunker(chunk_size=10, chunk_overlap=0, tokenizer="magic")


def test_tiktoken_tokenizer_is_used_when_available(monkeypatch) -> None:
    class FakeEncoding:
        def encode_ordinary(self, text: str) -> list[int]:
            return [ord(character) for character in text]

        def decode(self, ids: list[int]) -> str:
            return "".join(chr(value) for value in ids)

    fake_module = types.ModuleType("tiktoken")
    fake_module.get_encoding = lambda name: FakeEncoding()
    monkeypatch.setitem(sys.modules, "tiktoken", fake_module)

    chunker = TokenChunker(chunk_size=5, chunk_overlap=0, tokenizer="tiktoken")
    chunks = chunker.split_documents(
        [Document(page_content="abcdefghij", metadata={"source": "a.md"})]
    )

    assert chunker.tokenizer_name == "tiktoken:cl100k_base"
    assert chunker.count_tokens("abcde") == 5
    assert [chunk.page_content for chunk in chunks] == ["abcde", "fghij"]
    assert all(chunk.metadata["tokenizer"] == "tiktoken:cl100k_base" for chunk in chunks)


# -- cleaning and metadata -------------------------------------------------


def test_split_documents_can_skip_cleaning(monkeypatch) -> None:
    calls: list[str] = []
    original = chunking_module.clean_text

    def counting_clean(text):
        calls.append(text or "")
        return original(text)

    monkeypatch.setattr(chunking_module, "clean_text", counting_clean)

    fixed = FixedSizeChunker(chunk_size=70, chunk_overlap=0)
    fixed.split_documents([make_document()], clean=False)
    assert calls == []

    FixedSizeChunker(chunk_size=70, chunk_overlap=0).split_documents([make_document()])
    assert len(calls) == 1


def test_every_strategy_keeps_source_and_category_metadata() -> None:
    document = make_document()
    for strategy in ("fixed", "recursive", "token", "markdown"):
        chunks = get_chunker(strategy, 120, 20).split_documents([document])
        assert chunks, strategy
        for chunk in chunks:
            assert chunk.metadata["source"] == "linux_commands.md"
            assert chunk.metadata["category"] == "devops"
            assert chunk.metadata["strategy"] == strategy
            assert chunk.page_content.strip()


def test_chunk_ids_are_unique_across_identical_documents() -> None:
    first = make_document()
    second = Document(page_content=first.page_content, metadata={
        "source": "Other.md",
        "source_path": "devops/Other.md",
        "category": "devops",
    })
    chunks = FixedSizeChunker(chunk_size=80, chunk_overlap=0).split_documents(
        [first, second]
    )

    ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    assert len(ids) == len(set(ids))
