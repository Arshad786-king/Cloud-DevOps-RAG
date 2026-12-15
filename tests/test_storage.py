"""Tests for safe, streamed JSONL writing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import pytest

from src.common import JSONSerializationError, write_jsonl


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def test_write_jsonl_streams_a_generator(tmp_path: Path) -> None:
    def records() -> Iterator[dict]:
        for index in range(5):
            yield {"chunk_id": f"c{index}", "text": "línea " + str(index)}

    destination = write_jsonl(tmp_path / "out" / "chunks.jsonl", records())

    lines = read_lines(destination)
    assert len(lines) == 5
    assert json.loads(lines[0])["text"] == "línea 0"
    assert all(json.loads(line) for line in lines)


def test_write_jsonl_replaces_the_old_file(tmp_path: Path) -> None:
    target = tmp_path / "chunks.jsonl"
    target.write_text('{"stale": true}\n', encoding="utf-8")

    write_jsonl(target, [{"chunk_id": "new"}])

    assert read_lines(target) == ['{"chunk_id": "new"}']


def test_append_keeps_existing_records(tmp_path: Path) -> None:
    target = tmp_path / "chunks.jsonl"
    write_jsonl(target, [{"chunk_id": "one"}])
    write_jsonl(target, [{"chunk_id": "two"}], append=True)

    ids = [json.loads(line)["chunk_id"] for line in read_lines(target)]
    assert ids == ["one", "two"]


def test_append_creates_the_file_when_missing(tmp_path: Path) -> None:
    target = tmp_path / "chunks.jsonl"
    write_jsonl(target, [{"chunk_id": "one"}], append=True)
    assert target.exists()


def test_no_temporary_files_are_left_behind(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "chunks.jsonl", [{"chunk_id": "one"}])
    assert list(tmp_path.glob("*.tmp")) == []
    assert list(tmp_path.glob(".*.tmp")) == []


def test_invalid_record_raises_and_keeps_the_old_file(tmp_path: Path) -> None:
    target = tmp_path / "chunks.jsonl"
    write_jsonl(target, [{"chunk_id": "safe"}])

    with pytest.raises(JSONSerializationError) as info:
        write_jsonl(target, [{"chunk_id": "bad", "value": object()}])

    assert "not JSON serializable" in str(info.value)
    assert read_lines(target) == ['{"chunk_id": "safe"}']
    assert list(tmp_path.glob(".*.tmp")) == []


def test_unwritable_output_folder_raises_oserror(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("I am a file", encoding="utf-8")

    with pytest.raises(OSError):
        write_jsonl(blocker / "chunks.jsonl", [{"chunk_id": "one"}])


def test_jsonl_ends_with_a_newline(tmp_path: Path) -> None:
    target = write_jsonl(tmp_path / "chunks.jsonl", [{"chunk_id": "one"}])
    raw = target.read_text(encoding="utf-8")
    assert raw.endswith("\n")
