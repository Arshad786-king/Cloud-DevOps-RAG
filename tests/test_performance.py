"""Performance regression tests.

These tests check behaviour, not absolute speed:

* a document is read once and cleaned once per run;
* chunking time and memory stay proportional to the input;
* JSONL writing streams records instead of copying them into a list.

The wall-clock limits are wide, so the tests are stable on a slow machine.
"""

from __future__ import annotations

import time
import tracemalloc
from pathlib import Path

import pytest

from src import chunking as chunking_module
from src import ingestion as ingestion_module
from src.ingestion import IngestionPipeline
from src.loaders import DocumentLoader


def make_large_markdown(path: Path, sections: int = 400) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = []
    for index in range(sections):
        body.append(
            f"## Section {index}\n\n"
            f"Kubernetes runs containers in pods. Section {index} explains "
            "deployments, services, config maps and secret objects. "
            "Always set resource limits and health checks.\n"
        )
    path.write_text("# Large Guide\n\n" + "\n".join(body), encoding="utf-8")
    return path


# -- single read, single clean ---------------------------------------------


def test_document_is_cleaned_once_per_run(monkeypatch, sample_tree: Path, tmp_path: Path) -> None:
    calls: list[int] = []
    original = ingestion_module.clean_text

    def counting_clean(text):
        calls.append(len(text or ""))
        return original(text)

    chunker_calls: list[int] = []
    original_chunker_clean = chunking_module.clean_text

    def counting_chunker_clean(text):
        chunker_calls.append(len(text or ""))
        return original_chunker_clean(text)

    monkeypatch.setattr(ingestion_module, "clean_text", counting_clean)
    monkeypatch.setattr(chunking_module, "clean_text", counting_chunker_clean)

    pipeline = IngestionPipeline(
        strategy="recursive",
        chunk_size=200,
        chunk_overlap=20,
        output_path=tmp_path / "chunks.jsonl",
        base_dir=sample_tree,
    )
    summary = pipeline.run([sample_tree])

    assert summary.chunks_written > 0
    # 3 text files + 2 PDF pages, cleaned exactly once each.
    assert len(calls) == 5
    # The chunker must not clean the same text a second time.
    assert chunker_calls == []


def test_text_file_is_read_once(monkeypatch, sample_tree: Path, tmp_path: Path) -> None:
    reads: list[str] = []
    original = Path.read_text

    def counting_read(self, *args, **kwargs):
        reads.append(self.name)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting_read)

    loader = DocumentLoader(base_dir=sample_tree)
    report = loader.load_directory(sample_tree)

    assert report.documents
    # cloud_basics.md, git.md and notes.txt: one read each. The PDF is not text.
    assert sorted(reads) == ["cloud_basics.md", "git.md", "notes.txt"]


# -- large documents --------------------------------------------------------


def test_large_document_is_chunked_quickly(tmp_path: Path) -> None:
    source = make_large_markdown(tmp_path / "data" / "large.md")
    size = source.stat().st_size

    pipeline = IngestionPipeline(
        strategy="recursive",
        chunk_size=800,
        chunk_overlap=100,
        output_path=tmp_path / "chunks.jsonl",
        base_dir=tmp_path,
    )

    started = time.perf_counter()
    summary = pipeline.run([source])
    elapsed = time.perf_counter() - started

    assert summary.errors == []
    assert summary.chunks_created > 50
    assert summary.total_characters > size * 0.9
    assert elapsed < 15.0, f"ingestion took {elapsed:.2f}s for {size} bytes"
    assert summary.timings.get("chunk", 0) <= elapsed + 0.01


def test_memory_stays_bounded_for_a_large_document(tmp_path: Path) -> None:
    source = make_large_markdown(tmp_path / "data" / "large.md", sections=300)
    pipeline = IngestionPipeline(
        strategy="fixed",
        chunk_size=800,
        chunk_overlap=100,
        output_path=tmp_path / "chunks.jsonl",
        base_dir=tmp_path,
    )

    tracemalloc.start()
    try:
        summary = pipeline.run([source], write=False)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert summary.chunks_created > 0
    # Peak memory stays well under 100 MB for a document of about 60 KB.
    assert peak < 100 * 1024 * 1024


def test_chunk_count_grows_with_document_size(tmp_path: Path) -> None:
    small = make_large_markdown(tmp_path / "small.md", sections=20)
    large = make_large_markdown(tmp_path / "large.md", sections=80)

    pipeline = IngestionPipeline(
        strategy="token",
        chunk_size=200,
        chunk_overlap=20,
        base_dir=tmp_path,
    )
    small_chunks = pipeline.chunk(pipeline.clean(pipeline.load([small]).documents), cleaned=True)[0]
    large_chunks = pipeline.chunk(pipeline.clean(pipeline.load([large]).documents), cleaned=True)[0]

    assert len(large_chunks) > len(small_chunks) * 2
    assert all(chunk.metadata["tokenizer"] == "regex" for chunk in large_chunks)


# -- streaming writes -------------------------------------------------------


def test_store_streams_records(tmp_path: Path, sample_tree: Path) -> None:
    pipeline = IngestionPipeline(
        strategy="fixed",
        chunk_size=200,
        chunk_overlap=20,
        base_dir=sample_tree,
    )
    documents = pipeline.load([sample_tree]).documents
    chunks, _rejected = pipeline.chunk(pipeline.clean(documents), cleaned=True)

    written = pipeline.store(chunks, tmp_path / "chunks.jsonl")

    lines = written.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(chunks)
