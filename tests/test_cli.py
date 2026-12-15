"""Tests for the Week 1 command-line interface (``rag_cli.py``).

The CLI is called in-process, so no subprocess and no network are needed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import rag_cli
from src.logging_utils import reset_logging


@pytest.fixture(autouse=True)
def clean_logging():
    reset_logging()
    yield
    reset_logging()


@pytest.fixture
def cli_data(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    data.mkdir()
    devops = data / "devops"
    devops.mkdir()
    (devops / "docker.md").write_text(
        "# Docker\n\n## Images\n\n"
        "A Docker image is a read-only template. A container runs an image. "
        "Use docker build to create an image from a Dockerfile.\n",
        encoding="utf-8",
    )
    (devops / "notes.txt").write_text(
        "Kubernetes runs containers in pods.\n", encoding="utf-8"
    )
    return data


def cli_args(cli_data: Path, *extra: str) -> list[str]:
    """Build CLI arguments that approve the temporary data folder."""
    return ["-i", str(cli_data), "--allow-root", str(cli_data), *extra]


def test_cli_runs_and_writes_jsonl(cli_data: Path, tmp_path: Path, capsys) -> None:
    output = tmp_path / "out" / "chunks.jsonl"

    exit_code = rag_cli.main(
        cli_args(
            cli_data,
            "--strategy",
            "recursive",
            "--chunk-size",
            "200",
            "--overlap",
            "20",
            "--output",
            str(output),
        )
    )

    assert exit_code == 0
    printed = capsys.readouterr().out
    assert "Ingestion summary" in printed
    assert "Timings" in printed

    records = [
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert records
    assert {record["category"] for record in records} == {"devops"}


def test_cli_debug_logging_reaches_stderr(cli_data: Path, tmp_path: Path, capsys) -> None:
    exit_code = rag_cli.main(
        cli_args(
            cli_data,
            "--output",
            str(tmp_path / "chunks.jsonl"),
            "--log-level",
            "DEBUG",
        )
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "Ingestion started" in captured.err
    assert "Ingestion finished" in captured.err


def test_cli_verbose_flag_enables_debug(cli_data: Path, tmp_path: Path, capsys) -> None:
    exit_code = rag_cli.main(
        cli_args(cli_data, "--output", str(tmp_path / "chunks.jsonl"), "--verbose")
    )

    assert exit_code == 0
    assert "Loaded file" in capsys.readouterr().err


def test_cli_rejects_invalid_settings(cli_data: Path, tmp_path: Path, capsys) -> None:
    exit_code = rag_cli.main(
        cli_args(
            cli_data,
            "--strategy",
            "fixed",
            "--chunk-size",
            "100",
            "--overlap",
            "100",
            "--output",
            str(tmp_path / "chunks.jsonl"),
        )
    )

    assert exit_code == 2
    assert "chunk_overlap" in capsys.readouterr().err


def test_cli_reports_files_above_the_size_limit(
    cli_data: Path, tmp_path: Path, capsys
) -> None:
    exit_code = rag_cli.main(
        cli_args(
            cli_data,
            "--strategy",
            "fixed",
            "--output",
            str(tmp_path / "chunks.jsonl"),
            "--max-file-mb",
            "0.0001",
        )
    )

    assert exit_code == 1
    assert "above the" in capsys.readouterr().out


def test_cli_token_strategy_uses_regex_tokenizer(
    cli_data: Path, tmp_path: Path
) -> None:
    output = tmp_path / "token.jsonl"
    exit_code = rag_cli.main(
        [
            "-i",
            str(cli_data / "devops" / "notes.txt"),
            "--allow-root",
            str(cli_data),
            "--strategy",
            "token",
            "--chunk-size",
            "10",
            "--overlap",
            "0",
            "--output",
            str(output),
            "--tokenizer",
            "regex",
        ]
    )

    assert exit_code == 0
    records = [
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert all(record["tokenizer"] == "regex" for record in records)


def test_cli_no_write_mode(cli_data: Path, tmp_path: Path, capsys) -> None:
    output = tmp_path / "chunks.jsonl"
    exit_code = rag_cli.main(
        cli_args(cli_data, "--output", str(output), "--no-write")
    )

    assert exit_code == 0
    assert not output.exists()
    assert "(not written)" in capsys.readouterr().out


def test_cli_blocks_paths_outside_the_approved_folders(
    tmp_path: Path, capsys
) -> None:
    approved = tmp_path / "approved"
    approved.mkdir()
    (approved / "inside.md").write_text(
        "# Inside\n\nUseful text here.\n", encoding="utf-8"
    )

    outside = tmp_path / "outside" / "secret.md"
    outside.parent.mkdir()
    outside.write_text("# Secret\n\nPrivate words.\n", encoding="utf-8")

    exit_code = rag_cli.main(
        [
            "-i",
            str(approved),
            str(outside),
            "--allow-root",
            str(approved),
            "--output",
            str(tmp_path / "chunks.jsonl"),
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "outside the approved input folders" in captured.out
    assert "hint: inputs are sandboxed" in captured.out
    assert "Private words" not in (tmp_path / "chunks.jsonl").read_text(
        encoding="utf-8"
    )


def test_cli_no_sandbox_allows_any_folder(tmp_path: Path, capsys) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "doc.md").write_text("# Doc\n\nText for chunks.\n", encoding="utf-8")

    exit_code = rag_cli.main(
        [
            "-i",
            str(outside),
            "--no-sandbox",
            "--output",
            str(tmp_path / "chunks.jsonl"),
        ]
    )

    assert exit_code == 0
    assert "Ingestion summary" in capsys.readouterr().out
