"""Security tests: path traversal, size limits, extensions and secrets.

Every test is offline and uses temporary folders only.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.common import UnsupportedFileTypeError
from src.loaders import DocumentLoader
from src.security import (
    FileTooLargeError,
    PathTraversalError,
    enforce_file_size,
    ensure_within_roots,
    is_allowed_extension,
    is_secret_env_name,
    max_file_bytes_from_env,
    safe_filename,
    validate_input_file,
)

SECRET_PATTERN = re.compile(r"AIza[0-9A-Za-z_\-]{10,}|\bsk-[A-Za-z0-9]{16,}\b")


# -- path traversal ---------------------------------------------------------


def test_path_inside_root_is_accepted(tmp_path: Path) -> None:
    root = tmp_path / "data"
    nested = root / "cloud" / "aws.md"
    nested.parent.mkdir(parents=True)
    nested.write_text("# AWS", encoding="utf-8")

    assert ensure_within_roots(nested, [root]) == nested.resolve()
    assert ensure_within_roots(root / ".." / "data" / "cloud" / "aws.md", [root]) == (
        nested.resolve()
    )


def test_parent_traversal_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    outside = tmp_path / "secret.md"
    outside.write_text("private", encoding="utf-8")

    with pytest.raises(PathTraversalError):
        ensure_within_roots(root / ".." / "secret.md", [root])


def test_absolute_path_outside_root_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    outside = tmp_path / "elsewhere.md"
    outside.write_text("private", encoding="utf-8")

    with pytest.raises(PathTraversalError):
        ensure_within_roots(outside, [root])


def test_no_roots_means_no_restriction(tmp_path: Path) -> None:
    assert ensure_within_roots(tmp_path / "anything.md", None) == (
        tmp_path / "anything.md"
    ).resolve()


def test_symlink_escape_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("private", encoding="utf-8")
    link = root / "link.md"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):  # pragma: no cover - Windows rights
        pytest.skip("symlinks are not available for this user")

    with pytest.raises(PathTraversalError):
        ensure_within_roots(link, [root])


# -- extensions and size ----------------------------------------------------


def test_allowed_extensions() -> None:
    assert is_allowed_extension("doc.md")
    assert is_allowed_extension("DOC.MARKDOWN")
    assert is_allowed_extension("paper.pdf")
    assert not is_allowed_extension("run.sh")
    assert not is_allowed_extension("archive.zip")


def test_unsupported_extension_is_rejected(tmp_path: Path) -> None:
    script = tmp_path / "deploy.sh"
    script.write_text("rm -rf /", encoding="utf-8")

    with pytest.raises(UnsupportedFileTypeError):
        validate_input_file(script)


def test_oversized_file_is_rejected(tmp_path: Path) -> None:
    big = tmp_path / "big.txt"
    big.write_text("x" * 5000, encoding="utf-8")

    with pytest.raises(FileTooLargeError) as info:
        validate_input_file(big, max_bytes=1000)

    assert "RAG_MAX_FILE_BYTES" in str(info.value)

    enforce_file_size(big, 0)  # 0 disables the limit
    enforce_file_size(big, None)


def test_loader_rejects_file_outside_allowed_roots(tmp_path: Path) -> None:
    approved = tmp_path / "approved"
    approved.mkdir()
    outside = tmp_path / "outside.md"
    outside.write_text("# Outside", encoding="utf-8")

    loader = DocumentLoader(base_dir=tmp_path, allowed_roots=[approved])
    report = loader.load_paths([outside])

    assert report.documents == []
    assert len(report.errors) == 1
    assert "outside the approved input folders" in report.errors[0].reason


def test_loader_rejects_oversized_file(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "big.txt").write_text("word " * 1000, encoding="utf-8")

    loader = DocumentLoader(base_dir=tmp_path, max_file_bytes=64)
    report = loader.load_paths([data])

    assert report.documents == []
    assert any("above the" in error.reason for error in report.errors)


def test_directory_scan_does_not_follow_symlinked_folders(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "local.md").write_text("# Local", encoding="utf-8")

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("# Secret", encoding="utf-8")

    try:
        (data / "linked").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):  # pragma: no cover - Windows rights
        pytest.skip("symlinks are not available for this user")

    report = DocumentLoader(base_dir=tmp_path).load_directory(data)

    sources = {document.metadata["source"] for document in report.documents}
    assert sources == {"local.md"}


def test_directory_scan_skips_hidden_files(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / ".hidden.md").write_text("# Hidden", encoding="utf-8")
    (data / "visible.md").write_text("# Visible", encoding="utf-8")

    report = DocumentLoader(base_dir=tmp_path).load_directory(data)

    assert [doc.metadata["source"] for doc in report.documents] == ["visible.md"]


# -- environment and names --------------------------------------------------


def test_max_file_bytes_from_env(monkeypatch) -> None:
    monkeypatch.delenv("RAG_MAX_FILE_BYTES", raising=False)
    assert max_file_bytes_from_env(123) == 123

    monkeypatch.setenv("RAG_MAX_FILE_BYTES", "4096")
    assert max_file_bytes_from_env() == 4096

    monkeypatch.setenv("RAG_MAX_FILE_BYTES", "lots")
    assert max_file_bytes_from_env(777) == 777

    monkeypatch.setenv("RAG_MAX_FILE_BYTES", "-5")
    assert max_file_bytes_from_env(777) == 777


def test_secret_environment_names() -> None:
    assert is_secret_env_name("GEMINI_API_KEY")
    assert is_secret_env_name("github_token")
    assert is_secret_env_name("DB_PASSWORD")
    assert not is_secret_env_name("GEMINI_EMBEDDING_MODEL")
    assert not is_secret_env_name("RAG_LOG_LEVEL")


def test_safe_filename_removes_paths_and_control_characters() -> None:
    assert safe_filename("data/cloud/../../etc/passwd") == "passwd"
    assert safe_filename("bad\nname.md") == "bad_name.md"


def test_no_hardcoded_credentials_in_source() -> None:
    source_root = Path(__file__).resolve().parent.parent / "src"
    for path in source_root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not SECRET_PATTERN.search(text), f"possible secret in {path.name}"
