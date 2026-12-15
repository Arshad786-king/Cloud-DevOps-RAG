"""Tests for the ingestion pipeline and JSONL output."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.documents import Document

from src.chunking import BaseChunker
from src.common import ChunkConfigError
from src.ingestion import (
    IngestionPipeline,
    chunk_to_record,
    run_ingestion,
    validate_chunk,
)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@pytest.fixture
def pipeline(sample_tree: Path, tmp_path: Path) -> IngestionPipeline:
    return IngestionPipeline(
        strategy="recursive",
        chunk_size=200,
        chunk_overlap=20,
        output_path=tmp_path / "output" / "chunks.jsonl",
        base_dir=sample_tree,
    )


def test_pipeline_writes_jsonl(pipeline: IngestionPipeline, sample_tree: Path) -> None:
    summary = pipeline.run([sample_tree])

    assert summary.chunks_created > 0
    assert summary.chunks_written == summary.chunks_created
    output = Path(summary.output_path)
    assert output.exists()

    records = read_jsonl(output)
    assert len(records) == summary.chunks_created

    required = {
        "chunk_id",
        "chunk_index",
        "strategy",
        "source",
        "category",
        "text",
        "chunk_length",
        "metadata",
    }
    for record in records:
        assert required <= set(record)
        assert record["text"].strip()
        assert record["chunk_length"] == len(record["text"])
        assert record["strategy"] == "recursive"
        assert record["category"] in {"cloud", "devops", "general"}

    assert len({record["chunk_id"] for record in records}) == len(records)


def test_pipeline_summary_statistics(
    pipeline: IngestionPipeline, sample_tree: Path
) -> None:
    summary = pipeline.run([sample_tree])

    # 3 Markdown/TXT files plus a 2-page PDF
    assert summary.documents_loaded == 5
    assert summary.min_length > 0
    assert summary.max_length <= 200
    assert summary.min_length <= summary.average_length <= summary.max_length
    assert summary.categories["cloud"] >= 1
    assert summary.categories["devops"] >= 1
    assert "sources" in summary.as_dict()
    assert summary.errors == []


def test_each_strategy_runs_end_to_end(sample_tree: Path, tmp_path: Path) -> None:
    for strategy in ("fixed", "recursive", "token", "markdown"):
        summary = run_ingestion(
            [sample_tree],
            strategy=strategy,
            chunk_size=180,
            chunk_overlap=20,
            output_path=tmp_path / f"{strategy}.jsonl",
        )
        assert summary.chunks_written > 0, strategy
        assert summary.errors == [], strategy
        records = read_jsonl(Path(summary.output_path))
        assert all(record["strategy"] == strategy for record in records)


def test_semantic_pipeline_with_mock_embeddings(
    sample_tree: Path, tmp_path: Path, fake_embeddings
) -> None:
    pipeline = IngestionPipeline(
        strategy="semantic",
        chunk_size=150,
        chunk_overlap=20,
        output_path=tmp_path / "semantic.jsonl",
        base_dir=sample_tree,
        chunk_kwargs={"embeddings": fake_embeddings},
    )
    summary = pipeline.run([sample_tree / "devops"])

    assert summary.chunks_written > 0
    assert summary.errors == []
    assert all(
        record["strategy"] == "semantic" for record in read_jsonl(Path(summary.output_path))
    )


def test_missing_input_does_not_crash(tmp_path: Path) -> None:
    summary = run_ingestion(
        [tmp_path / "nope"],
        strategy="fixed",
        output_path=tmp_path / "chunks.jsonl",
    )
    assert summary.chunks_created == 0
    assert summary.errors
    assert summary.errors[0]["reason"] == "path not found"


def test_bad_file_does_not_stop_pipeline(
    sample_tree: Path, corrupted_pdf: Path, tmp_path: Path
) -> None:
    summary = run_ingestion(
        [corrupted_pdf, sample_tree / "devops"],
        strategy="fixed",
        chunk_size=200,
        chunk_overlap=20,
        output_path=tmp_path / "chunks.jsonl",
    )
    assert summary.chunks_written > 0
    assert any("broken.pdf" in error["path"] for error in summary.errors)


def test_empty_documents_are_rejected(tmp_path: Path) -> None:
    empty = tmp_path / "empty.md"
    empty.write_text("   \n\n", encoding="utf-8")

    summary = run_ingestion(
        [empty], strategy="fixed", output_path=tmp_path / "chunks.jsonl"
    )
    assert summary.chunks_created == 0
    assert summary.chunks_written == 0


def test_no_write_mode(pipeline: IngestionPipeline, sample_tree: Path) -> None:
    summary = pipeline.run([sample_tree], write=False)
    assert summary.chunks_created > 0
    assert summary.chunks_written == 0
    assert summary.output_path is None


def test_append_mode(sample_tree: Path, tmp_path: Path) -> None:
    output = tmp_path / "chunks.jsonl"
    first = run_ingestion(
        [sample_tree / "cloud"], strategy="fixed", chunk_size=150,
        chunk_overlap=10, output_path=output,
    )
    second = run_ingestion(
        [sample_tree / "cloud"], strategy="fixed", chunk_size=150,
        chunk_overlap=10, output_path=output, append=True,
    )
    records = read_jsonl(output)
    assert len(records) == first.chunks_written + second.chunks_written


def test_validate_chunk_rejects_bad_chunks() -> None:
    good = Document(
        page_content="Some useful text.",
        metadata={
            "source": "a.md",
            "category": "devops",
            "strategy": "fixed",
            "chunk_index": 0,
            "chunk_id": "abc",
        },
    )
    assert validate_chunk(good) == (True, "")

    empty = Document(page_content="   ", metadata=dict(good.metadata))
    assert validate_chunk(empty)[0] is False

    missing = Document(
        page_content="Text", metadata={"chunk_id": "x", "chunk_index": 0}
    )
    assert validate_chunk(missing)[0] is False


def test_chunk_to_record_keeps_headings() -> None:
    chunk = Document(
        page_content="## Section\n\nText",
        metadata={
            "source": "doc.md",
            "category": "cloud",
            "strategy": "markdown",
            "chunk_index": 2,
            "chunk_id": "id-2",
            "h2": "Section",
            "heading_path": "Doc > Section",
        },
    )
    record = chunk_to_record(chunk)
    assert record["h2"] == "Section"
    assert record["heading_path"] == "Doc > Section"
    assert record["metadata"]["chunk_id"] == "id-2"
    assert record["chunk_index"] == 2


def test_invalid_pipeline_settings_raise(tmp_path: Path) -> None:
    with pytest.raises(ChunkConfigError):
        IngestionPipeline(strategy="fixed", chunk_size=100, chunk_overlap=100,
                          output_path=tmp_path / "x.jsonl")
    with pytest.raises(ValueError):
        IngestionPipeline(strategy="unknown", output_path=tmp_path / "x.jsonl")


def test_metadata_is_preserved_across_strategies(
    sample_tree: Path, tmp_path: Path
) -> None:
    for strategy in ("fixed", "recursive", "token", "markdown"):
        summary = run_ingestion(
            [sample_tree / "cloud"],
            strategy=strategy,
            chunk_size=180,
            chunk_overlap=20,
            output_path=tmp_path / f"{strategy}-meta.jsonl",
            base_dir=sample_tree,
        )
        for record in read_jsonl(Path(summary.output_path)):
            assert record["source"] == "cloud_basics.md"
            assert record["source_path"] == "cloud/cloud_basics.md"
            assert record["file_type"] == "markdown"
            assert record["category"] == "cloud"
            assert record["chunk_index"] >= 0


# -- observability and failure handling ------------------------------------


def test_summary_reports_stage_timings(
    pipeline: IngestionPipeline, sample_tree: Path
) -> None:
    summary = pipeline.run([sample_tree])

    assert set(summary.timings) >= {"load", "clean", "chunk", "write"}
    assert all(value >= 0 for value in summary.timings.values())
    assert summary.duration_seconds > 0
    report = summary.format_report()
    assert "Timings         :" in report
    assert summary.as_dict()["timings"] == summary.timings


def test_token_records_include_the_tokenizer(tmp_path: Path, sample_tree: Path) -> None:
    output = tmp_path / "token.jsonl"
    summary = run_ingestion(
        [sample_tree / "devops"],
        strategy="token",
        chunk_size=100,
        chunk_overlap=10,
        output_path=output,
        base_dir=sample_tree,
    )

    records = read_jsonl(output)
    assert summary.chunks_written == len(records) > 0
    assert all(record["tokenizer"] == "regex" for record in records)


def test_serialization_error_is_reported_not_raised(
    tmp_path: Path, sample_tree: Path
) -> None:
    class BadChunker(BaseChunker):
        name = "fixed"

        def split_text(self, text, metadata=None):
            return [Document(page_content="text", metadata={"bad": object()})]

    pipeline = IngestionPipeline(
        strategy="fixed",
        chunker=BadChunker(200, 20),
        output_path=tmp_path / "chunks.jsonl",
        base_dir=sample_tree,
    )
    summary = pipeline.run([sample_tree / "cloud"])

    assert summary.chunks_written == 0
    assert any("not JSON serializable" in error["reason"] for error in summary.errors)
    assert not (tmp_path / "chunks.jsonl").exists()


def test_unwritable_output_path_is_reported(
    tmp_path: Path, sample_tree: Path
) -> None:
    blocker = tmp_path / "blocked"
    blocker.write_text("not a folder", encoding="utf-8")

    summary = run_ingestion(
        [sample_tree / "cloud"],
        strategy="fixed",
        chunk_size=200,
        chunk_overlap=20,
        output_path=blocker / "chunks.jsonl",
        base_dir=sample_tree,
    )

    assert summary.chunks_written == 0
    assert summary.errors
    assert "blocked" in summary.errors[-1]["path"]
    assert summary.duration_seconds > 0


def test_security_errors_do_not_stop_other_documents(
    tmp_path: Path, sample_tree: Path
) -> None:
    outside = tmp_path / "outside.md"
    outside.write_text("# Outside\n\nSecret text.\n", encoding="utf-8")

    summary = run_ingestion(
        [outside, sample_tree / "cloud"],
        strategy="fixed",
        chunk_size=200,
        chunk_overlap=20,
        output_path=tmp_path / "chunks.jsonl",
        base_dir=sample_tree,
        allowed_roots=[sample_tree],
    )

    assert summary.chunks_written > 0
    assert any("outside the approved" in error["reason"] for error in summary.errors)
    records = read_jsonl(Path(summary.output_path))
    assert all(record["source"] == "cloud_basics.md" for record in records)
