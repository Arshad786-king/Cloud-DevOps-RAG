"""Tests for the document loaders."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.common import CorruptedDocumentError, UnsupportedFileTypeError
from src.loaders import DocumentLoader, load_documents


def test_load_txt_and_metadata(sample_tree: Path) -> None:
    loader = DocumentLoader(base_dir=sample_tree)
    documents = loader.load_file(sample_tree / "devops" / "notes.txt")

    assert len(documents) == 1
    metadata = documents[0].metadata
    assert metadata["source"] == "notes.txt"
    assert metadata["file_type"] == "text"
    assert metadata["category"] == "devops"
    assert metadata["source_path"] == "devops/notes.txt"
    assert "ls -la" in documents[0].page_content


def test_load_markdown_title_and_category(sample_tree: Path) -> None:
    loader = DocumentLoader(base_dir=sample_tree)
    documents = loader.load_file(sample_tree / "cloud" / "cloud_basics.md")

    assert len(documents) == 1
    metadata = documents[0].metadata
    assert metadata["file_type"] == "markdown"
    assert metadata["category"] == "cloud"
    assert metadata["title"] == "Cloud Basics"


def test_load_pdf_pages_and_page_numbers(sample_tree: Path) -> None:
    loader = DocumentLoader(base_dir=sample_tree)
    documents = loader.load_file(sample_tree / "pdf" / "cloud_paper.pdf")

    assert len(documents) == 2
    assert [doc.metadata["page"] for doc in documents] == [1, 2]
    assert documents[0].metadata["file_type"] == "pdf"
    assert "Cloud computing basics" in documents[0].page_content
    assert "Amazon S3" in documents[1].page_content


def test_load_directory_recursive(sample_tree: Path) -> None:
    loader = DocumentLoader(base_dir=sample_tree, recursive=True)
    report = loader.load_directory(sample_tree)

    sources = {doc.metadata["source"] for doc in report.documents}
    assert sources == {"cloud_basics.md", "git.md", "notes.txt", "cloud_paper.pdf"}
    # The .sh file is unsupported and must be listed as skipped.
    assert any(path.endswith("demo.sh") for path in report.skipped)
    assert report.errors == []


def test_load_directory_not_recursive(sample_tree: Path) -> None:
    loader = DocumentLoader(base_dir=sample_tree, recursive=False)
    report = loader.load_directory(sample_tree)
    assert report.documents == []


def test_multiple_paths(sample_tree: Path) -> None:
    loader = DocumentLoader(base_dir=sample_tree)
    report = loader.load_paths(
        [sample_tree / "cloud", sample_tree / "devops" / "notes.txt"]
    )

    assert len(report.documents) == 2
    categories = {doc.metadata["category"] for doc in report.documents}
    assert categories == {"cloud", "devops"}


def test_missing_file_raises(sample_tree: Path) -> None:
    loader = DocumentLoader(base_dir=sample_tree)
    with pytest.raises(FileNotFoundError):
        loader.load_file(sample_tree / "does_not_exist.md")


def test_missing_path_is_reported_not_raised(tmp_path: Path) -> None:
    loader = DocumentLoader(base_dir=tmp_path)
    report = loader.load_paths([tmp_path / "missing" / "file.md"])

    assert report.documents == []
    assert len(report.errors) == 1
    assert "not found" in report.errors[0].reason


def test_empty_file_is_skipped(empty_file: Path) -> None:
    loader = DocumentLoader(base_dir=empty_file.parent)
    assert loader.load_file(empty_file) == []

    report = loader.load_paths([empty_file])
    assert report.documents == []
    assert report.skipped


def test_unsupported_format_raises(sample_tree: Path) -> None:
    loader = DocumentLoader(base_dir=sample_tree)
    with pytest.raises(UnsupportedFileTypeError):
        loader.load_file(sample_tree / "scripts" / "demo.sh")


def test_corrupted_pdf_is_handled(corrupted_pdf: Path) -> None:
    loader = DocumentLoader(base_dir=corrupted_pdf.parent)
    with pytest.raises(CorruptedDocumentError):
        loader.load_file(corrupted_pdf)

    report = loader.load_paths([corrupted_pdf])
    assert report.documents == []
    assert len(report.errors) == 1


def test_category_override(sample_tree: Path) -> None:
    loader = DocumentLoader(base_dir=sample_tree)
    documents = loader.load_file(sample_tree / "devops" / "git.md", category="custom")
    assert documents[0].metadata["category"] == "custom"


def test_load_documents_helper(sample_tree: Path) -> None:
    report = load_documents([sample_tree / "devops"], base_dir=sample_tree)
    assert len(report.documents) == 2
    assert report.file_count == 2


def test_markdown_variants_are_loaded(tmp_path: Path) -> None:
    (tmp_path / "guide.markdown").write_text("# Guide\n\nText here.\n", encoding="utf-8")

    documents = DocumentLoader(base_dir=tmp_path).load_file(tmp_path / "guide.markdown")

    assert documents[0].metadata["file_type"] == "markdown"
    assert documents[0].metadata["title"] == "Guide"


def test_multiple_files_are_loaded_in_order(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# A\n\nAlpha.\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Bravo.\n", encoding="utf-8")

    report = load_documents([tmp_path / "a.md", tmp_path / "b.txt"], base_dir=tmp_path)

    assert [doc.metadata["source"] for doc in report.documents] == ["a.md", "b.txt"]
    assert report.file_count == 2
    assert report.errors == []


def test_missing_directory_is_reported(tmp_path: Path) -> None:
    report = DocumentLoader(base_dir=tmp_path).load_directory(tmp_path / "absent")

    assert report.documents == []
    assert report.errors[0].reason == "directory not found"


def test_path_that_is_not_a_directory_is_reported(tmp_path: Path) -> None:
    file_path = tmp_path / "file.md"
    file_path.write_text("text", encoding="utf-8")

    report = DocumentLoader(base_dir=tmp_path).load_directory(file_path)

    assert report.documents == []
    assert report.errors[0].reason == "not a directory"


def test_directory_load_is_not_recursive_when_asked(
    sample_tree: Path, tmp_path: Path
) -> None:
    (sample_tree / "top.md").write_text("# Top\n\nTop text.\n", encoding="utf-8")

    report = DocumentLoader(base_dir=sample_tree, recursive=False).load_directory(
        sample_tree
    )

    assert [doc.metadata["source"] for doc in report.documents] == ["top.md"]


def test_load_report_summary_counts_files(sample_tree: Path) -> None:
    report = DocumentLoader(base_dir=sample_tree).load_directory(sample_tree)
    summary = report.summary()

    assert summary["files_loaded"] == 4
    assert summary["documents"] == 5
    assert summary["errors"] == []
