"""Stage 2 indexing tests. No Gemini call is made."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.indexing import (
    ChunkIndexer,
    ChunksFileError,
    EmbeddingMismatchError,
    index_status,
    open_collection,
    read_chunks,
)
from tests.stage2_fakes import (
    SAMPLE_CHUNKS,
    FailingEmbeddings,
    HashEmbeddings,
    chunk_record,
    write_chunks,
)


def indexer(tmp_path: Path, embeddings=None, **kwargs) -> ChunkIndexer:
    return ChunkIndexer(
        embeddings=embeddings or HashEmbeddings(),
        chunks_path=kwargs.pop("chunks_path", tmp_path / "chunks.jsonl"),
        index_dir=kwargs.pop("index_dir", tmp_path / "index"),
        collection_name=kwargs.pop("collection_name", "test_collection"),
        **kwargs,
    )


# -- reading the JSONL file -------------------------------------------------


def test_read_chunks_returns_valid_records(tmp_path: Path) -> None:
    path = write_chunks(tmp_path / "chunks.jsonl", SAMPLE_CHUNKS)

    chunks = read_chunks(path)

    assert chunks.count == 4
    assert chunks.problems == []
    assert chunks.sha256
    assert chunks.strategy_counts == {"markdown": 4}
    first = chunks.records[0]
    assert first["chunk_id"] == "docker::0000"
    assert first["source"] == "docker.md"
    assert first["heading_path"] == "Docker Basics > Containers"
    assert first["category"] == "devops"


def test_read_chunks_skips_bad_lines_and_reports_them(tmp_path: Path) -> None:
    path = tmp_path / "chunks.jsonl"
    lines = [
        json.dumps(SAMPLE_CHUNKS[0]),
        "{this is not json",
        json.dumps({"chunk_id": "no-text"}),
        json.dumps({"text": "no id or source"}),
        json.dumps(SAMPLE_CHUNKS[1]),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    chunks = read_chunks(path)

    assert chunks.count == 2
    assert len(chunks.problems) == 3
    assert any("not valid JSON" in problem for problem in chunks.problems)
    assert any("missing or empty field 'text'" in problem for problem in chunks.problems)


def test_duplicate_chunk_ids_are_skipped_and_reported(tmp_path: Path) -> None:
    duplicate = chunk_record("same-id", "Docker container text about images.")
    path = write_chunks(
        tmp_path / "chunks.jsonl",
        [duplicate, duplicate, chunk_record("other-id", "Kubernetes pod text.")],
    )

    chunks = read_chunks(path)

    assert chunks.count == 2
    assert any("duplicate chunk_id" in problem for problem in chunks.problems)


def test_missing_chunks_file_has_a_clear_message(tmp_path: Path) -> None:
    with pytest.raises(ChunksFileError, match="Run the Week 1 ingestion"):
        read_chunks(tmp_path / "missing.jsonl")


def test_empty_chunks_file_has_a_clear_message(tmp_path: Path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("\n\n", encoding="utf-8")

    with pytest.raises(ChunksFileError, match="empty"):
        read_chunks(path)


def test_file_without_valid_chunks_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"chunk_id": "x"}\n{"chunk_id": "y"}\n', encoding="utf-8")

    with pytest.raises(ChunksFileError, match="No valid chunks"):
        read_chunks(path)


# -- building the index -----------------------------------------------------


def test_build_stores_every_chunk_once(tmp_path: Path) -> None:
    chunks_path = write_chunks(tmp_path / "chunks.jsonl", SAMPLE_CHUNKS)
    embeddings = HashEmbeddings()

    stats = indexer(tmp_path, embeddings, chunks_path=chunks_path).build()

    assert stats.error is None
    assert stats.chunks_in_file == 4
    assert stats.added == 4
    assert stats.updated == 0
    assert stats.indexed_total == 4
    assert stats.removed == 0
    assert stats.up_to_date is False
    assert (tmp_path / "index" / "manifest.json").exists()

    status = index_status(tmp_path / "index", "test_collection")
    assert status["count"] == 4
    assert status["manifest"]["chunks_count"] == 4


def test_stored_metadata_and_text_survive(tmp_path: Path) -> None:
    chunks_path = write_chunks(tmp_path / "chunks.jsonl", SAMPLE_CHUNKS)
    indexer(tmp_path, HashEmbeddings(), chunks_path=chunks_path).build()

    collection = open_collection(tmp_path / "index", "test_collection")
    stored = collection.get(ids=["aws_ec2::0000"], include=["documents", "metadatas"])

    metadata = stored["metadatas"][0]
    assert stored["documents"][0].startswith("Amazon EC2 gives virtual servers")
    assert metadata["source"] == "aws_services.md"
    assert metadata["source_path"] == "data/cloud/aws_services.md"
    assert metadata["heading_path"] == "Core AWS Services > Amazon EC2"
    assert metadata["category"] == "cloud"
    assert metadata["chunk_id"] == "aws_ec2::0000"
    assert metadata["text_hash"]


def test_second_build_does_not_embed_again(tmp_path: Path) -> None:
    chunks_path = write_chunks(tmp_path / "chunks.jsonl", SAMPLE_CHUNKS)
    embeddings = HashEmbeddings()
    instance = indexer(tmp_path, embeddings, chunks_path=chunks_path)

    instance.build()
    stats = instance.build()

    assert len(embeddings.document_calls) == 1
    assert stats.added == 0
    assert stats.updated == 0
    assert stats.unchanged == 4
    assert stats.up_to_date is True
    assert stats.indexed_total == 4


def test_changed_text_is_embedded_again(tmp_path: Path) -> None:
    chunks_path = write_chunks(tmp_path / "chunks.jsonl", SAMPLE_CHUNKS)
    embeddings = HashEmbeddings()
    instance = indexer(tmp_path, embeddings, chunks_path=chunks_path)
    instance.build()

    changed = dict(SAMPLE_CHUNKS[0])
    changed["text"] = "A Docker container is a running process. A volume keeps data."
    write_chunks(chunks_path, [changed, *SAMPLE_CHUNKS[1:]])
    stats = instance.build()

    assert stats.updated == 1
    assert stats.added == 0
    assert stats.unchanged == 3
    assert len(embeddings.document_calls) == 2
    stored = open_collection(tmp_path / "index", "test_collection").get(
        ids=["docker::0000"], include=["documents"]
    )
    assert "A volume keeps data." in stored["documents"][0]


def test_removed_chunk_is_deleted_from_the_index(tmp_path: Path) -> None:
    chunks_path = write_chunks(tmp_path / "chunks.jsonl", SAMPLE_CHUNKS)
    instance = indexer(tmp_path, HashEmbeddings(), chunks_path=chunks_path)
    instance.build()

    write_chunks(chunks_path, SAMPLE_CHUNKS[1:])
    stats = instance.build()

    assert stats.removed == 1
    assert stats.indexed_total == 3
    collection = open_collection(tmp_path / "index", "test_collection")
    assert collection.get(ids=["docker::0000"])["ids"] == []


def test_force_re_embeds_unchanged_chunks(tmp_path: Path) -> None:
    chunks_path = write_chunks(tmp_path / "chunks.jsonl", SAMPLE_CHUNKS)
    embeddings = HashEmbeddings()
    instance = indexer(tmp_path, embeddings, chunks_path=chunks_path)
    instance.build()

    stats = instance.build(force=True)

    assert stats.updated == 4
    assert stats.added == 0
    assert len(embeddings.document_calls) == 2
    assert stats.indexed_total == 4


def test_rebuild_starts_from_an_empty_collection(tmp_path: Path) -> None:
    chunks_path = write_chunks(tmp_path / "chunks.jsonl", SAMPLE_CHUNKS)
    instance = indexer(tmp_path, HashEmbeddings(), chunks_path=chunks_path)
    instance.build()

    stats = instance.build(rebuild=True)

    assert stats.added == 4
    assert stats.indexed_total == 4


# -- failure handling -------------------------------------------------------


def test_quota_error_leaves_the_index_unchanged(tmp_path: Path) -> None:
    from src.common import QuotaExhaustedError

    chunks_path = write_chunks(tmp_path / "chunks.jsonl", SAMPLE_CHUNKS)
    indexer(tmp_path, HashEmbeddings(), chunks_path=chunks_path).build()

    changed = [dict(SAMPLE_CHUNKS[0])]
    changed[0]["text"] = "A completely new Docker text about volumes."
    write_chunks(chunks_path, [*changed, *SAMPLE_CHUNKS[1:]])

    failing = FailingEmbeddings(
        error=QuotaExhaustedError("Gemini says the embedding quota is used up.")
    )
    stats = indexer(tmp_path, failing, chunks_path=chunks_path).build()

    assert stats.error is not None
    assert "quota" in stats.error.lower()
    assert stats.hint
    assert "not changed" in stats.hint.lower()
    assert index_status(tmp_path / "index", "test_collection")["count"] == 4


def test_partial_embedding_result_is_rejected(tmp_path: Path) -> None:
    chunks_path = write_chunks(tmp_path / "chunks.jsonl", SAMPLE_CHUNKS)
    failing = FailingEmbeddings(short_result=True)

    with pytest.raises(EmbeddingMismatchError):
        indexer(tmp_path, failing, chunks_path=chunks_path).build()

    assert index_status(tmp_path / "index", "test_collection")["count"] == 0


def test_missing_embeddings_package_error_is_clear(tmp_path: Path) -> None:
    chunks_path = write_chunks(tmp_path / "chunks.jsonl", [SAMPLE_CHUNKS[0]])

    class NoModel:
        def embed_documents(self, texts, **kwargs):
            raise AssertionError("must not be reached")

    # The indexer asks for a real model only when none is given; here we show
    # that a missing key is reported, not a crash with a stack trace.
    from src.common import MissingAPIKeyError

    class Keyless(FailingEmbeddings):
        def embed_documents(self, texts, **kwargs):
            raise MissingAPIKeyError("Semantic chunking needs a Gemini API key.")

    stats = indexer(tmp_path, Keyless(), chunks_path=chunks_path).build()

    assert stats.error is not None
    assert "Gemini API key" in stats.error
    assert stats.indexed_total == 0
