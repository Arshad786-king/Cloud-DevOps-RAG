"""Stage 2 retrieval tests, using a real local ChromaDB and fake embeddings."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.indexing import ChunkIndexer, open_collection
from src.retrieval import (
    RetrievalError,
    Retriever,
    format_sources,
    validate_question,
)
from tests.stage2_fakes import SAMPLE_CHUNKS, HashEmbeddings, write_chunks

COLLECTION = "retrieval_test"


def build_index(tmp_path: Path, records=None) -> tuple[Path, HashEmbeddings]:
    embeddings = HashEmbeddings()
    chunks_path = write_chunks(tmp_path / "chunks.jsonl", records or SAMPLE_CHUNKS)
    ChunkIndexer(
        embeddings=embeddings,
        chunks_path=chunks_path,
        index_dir=tmp_path / "index",
        collection_name=COLLECTION,
    ).build()
    return tmp_path / "index", embeddings


def make_retriever(tmp_path: Path, records=None) -> Retriever:
    index_dir, _ = build_index(tmp_path, records)
    return Retriever(
        embeddings=HashEmbeddings(),
        index_dir=index_dir,
        collection_name=COLLECTION,
        min_score=0.2,
    )


# -- question validation ----------------------------------------------------


@pytest.mark.parametrize("question", ["", "   ", "???", "a" * 1001])
def test_invalid_questions_are_rejected(question: str) -> None:
    with pytest.raises(ValueError):
        validate_question(question)


def test_question_whitespace_is_normalized() -> None:
    assert validate_question("  What   is\tAWS EC2? ") == "What is AWS EC2?"


def test_top_k_out_of_range_is_rejected(tmp_path: Path) -> None:
    retriever = make_retriever(tmp_path)

    with pytest.raises(ValueError, match="top_k"):
        retriever.search("docker container", top_k=0)


# -- searching --------------------------------------------------------------


def results_are_ranked(result) -> bool:
    """The docker chunk must score higher than the unrelated chunks."""
    docker = next(c for c in result.chunks if c.chunk_id == "docker::0000")
    return all(docker.score >= chunk.score for chunk in result.chunks)


def test_most_relevant_chunk_comes_first(tmp_path: Path) -> None:
    retriever = make_retriever(tmp_path)

    result = retriever.search("docker container image", top_k=3, min_score=0.0)

    assert result.has_context
    assert result.chunks[0].chunk_id == "docker::0000"
    scores = [chunk.score for chunk in result.chunks]
    assert scores == sorted(scores, reverse=True)
    assert results_are_ranked(result)


def test_metadata_is_preserved(tmp_path: Path) -> None:
    retriever = make_retriever(tmp_path)

    result = retriever.search("Amazon EC2 instance security group", top_k=1)
    chunk = result.chunks[0]

    assert chunk.chunk_id == "aws_ec2::0000"
    assert chunk.source == "aws_services.md"
    assert chunk.source_path == "data/cloud/aws_services.md"
    assert chunk.heading_path == "Core AWS Services > Amazon EC2"
    assert chunk.category == "cloud"
    assert chunk.chunk_index == 0
    assert chunk.strategy == "markdown"
    assert 0.0 <= chunk.score <= 1.0
    assert "aws_services.md" in format_sources(result.chunks)


def test_top_k_limits_the_number_of_chunks(tmp_path: Path) -> None:
    retriever = make_retriever(tmp_path)

    result = retriever.search("container pod server permission", top_k=2)

    assert len(result.chunks) <= 2


def test_category_filter_keeps_only_that_category(tmp_path: Path) -> None:
    retriever = make_retriever(tmp_path)

    result = retriever.search("virtual server cloud", top_k=4, category="cloud")

    assert result.chunks
    assert all(chunk.category == "cloud" for chunk in result.chunks)


def test_unknown_category_reports_a_reason(tmp_path: Path) -> None:
    retriever = make_retriever(tmp_path)

    result = retriever.search("docker container", top_k=4, category="security")

    assert not result.has_context
    assert result.reason is not None
    assert "security" in result.reason


def test_threshold_rejects_weak_matches(tmp_path: Path) -> None:
    retriever = make_retriever(tmp_path)

    result = retriever.search("quantum physics of black holes", min_score=0.8)

    assert not result.has_context
    assert result.reason is not None
    assert "No chunk was close enough" in result.reason


def test_empty_index_reports_a_reason(tmp_path: Path) -> None:
    index_dir = tmp_path / "empty-index"
    open_collection(index_dir, COLLECTION)

    retriever = Retriever(
        embeddings=HashEmbeddings(),
        index_dir=index_dir,
        collection_name=COLLECTION,
        min_score=0.0,
    )
    result = retriever.search("docker container")

    assert not result.has_context
    assert "empty" in (result.reason or "").lower()


def test_missing_index_directory_raises(tmp_path: Path) -> None:
    retriever = Retriever(
        embeddings=HashEmbeddings(),
        index_dir=tmp_path / "does-not-exist",
        collection_name=COLLECTION,
    )

    with pytest.raises(RetrievalError, match="python indexing.py"):
        retriever.search("docker container")


def test_query_is_embedded_once(tmp_path: Path) -> None:
    retriever = make_retriever(tmp_path)

    retriever.search("docker container")
    retriever.search("kubernetes pod")

    assert retriever.embeddings.query_calls == [
        "docker container",
        "kubernetes pod",
    ]


def test_page_number_is_kept_when_present(tmp_path: Path) -> None:
    from tests.stage2_fakes import chunk_record

    records = [
        chunk_record(
            "pdf::0001",
            "Amazon S3 stores objects in buckets. A bucket has a global name.",
            source="cloud_paper.pdf",
            category="cloud",
            heading="Cloud paper",
            page=2,
        )
    ]
    retriever = make_retriever(tmp_path, records)

    result = retriever.search("S3 bucket objects", top_k=1)

    assert result.chunks[0].page == 2
    assert "page 2" in format_sources(result.chunks)
