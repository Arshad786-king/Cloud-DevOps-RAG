"""Offline tests for Gemini embedding pacing, backoff and quota handling.

No test in this file calls the real Gemini API. A mock embeddings object
records each call and returns scripted errors.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.chunking import SemanticChunker
from src.common import (
    QuotaExhaustedError,
    RateLimitError,
)
from src.config import (
    BatchedEmbeddings,
    create_gemini_embeddings,
)
from src.ingestion import IngestionPipeline

TRANSIENT_ERROR = (
    "429 RESOURCE_EXHAUSTED. ... Embed content requests per minute limit "
    "exceeded on Free Tier."
)
# Real per-minute error text. It also says "quota exceeded" and "billing",
# so it must be retried, not treated as an exhausted quota.
REAL_PER_MINUTE_ERROR = (
    "429 You exceeded your current quota, please check your plan and billing "
    "details. Quota exceeded for metric: "
    "generativelanguage.googleapis.com/embed_content_free_tier_requests, "
    "limit: 100, model: gemini-embedding-1.0, description: Embed content "
    "requests per minute limit exceeded on Free Tier. quota_id: "
    "EmbedContentRequestsPerMinutePerUserPerProjectPerModel-FreeTier"
)

QUOTA_ERROR = (
    "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: "
    "generativelanguage.googleapis.com/embed_content_free_tier_requests, "
    "limit: 1000, model: gemini-embedding-1.0, description: Embed content "
    "requests per day limit exceeded on Free Tier. quota_id: "
    "EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier"
)


class ScriptedEmbeddings(Embeddings):
    """Mock embeddings that can fail a given number of times first."""

    def __init__(self, failures: int = 0, error: str = TRANSIENT_ERROR) -> None:
        self.failures = failures
        self.error = error
        self.calls: list[list[str]] = []

    def embed_documents(self, texts, **kwargs):
        self.calls.append(list(texts))
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError(self.error)
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text):
        self.calls.append([text])
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError(self.error)
        return [float(len(text)), 1.0]


class SleepRecorder:
    """Collect requested waits instead of sleeping."""

    def __init__(self) -> None:
        self.waits: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.waits.append(round(float(seconds), 2))


def make_embeddings(inner: ScriptedEmbeddings, **kwargs) -> tuple[BatchedEmbeddings, SleepRecorder]:
    sleep = SleepRecorder()
    wrapper = BatchedEmbeddings(
        inner,
        batch_size=kwargs.get("batch_size", 100),
        batch_delay=kwargs.get("batch_delay", 0.0),
        max_retries=kwargs.get("max_retries", 4),
        base_delay=kwargs.get("base_delay", 5.0),
        max_delay=kwargs.get("max_delay", 60.0),
        sleep=sleep,
    )
    return wrapper, sleep


# -- batching ---------------------------------------------------------------


def test_texts_are_sent_in_configured_batches() -> None:
    inner = ScriptedEmbeddings()
    wrapper, _ = make_embeddings(inner, batch_size=2)

    vectors = wrapper.embed_documents(["a", "bb", "ccc", "dddd", "eeeee"])

    assert [len(call) for call in inner.calls] == [2, 2, 1]
    assert vectors == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.0], [5.0, 1.0]]


def test_delay_is_waited_between_batches_only() -> None:
    inner = ScriptedEmbeddings()
    wrapper, sleep = make_embeddings(inner, batch_size=2, batch_delay=0.5)

    wrapper.embed_documents(["a", "b", "c", "d", "e"])

    assert inner.calls and len(inner.calls) == 3
    assert sleep.waits == [0.5, 0.5]


def test_repeated_texts_are_embedded_once() -> None:
    inner = ScriptedEmbeddings()
    wrapper, _ = make_embeddings(inner)

    first = wrapper.embed_documents(["git merge", "docker run", "git merge"])
    second = wrapper.embed_documents(["docker run"])

    assert len(inner.calls) == 1
    assert inner.calls[0] == ["git merge", "docker run"]
    assert first[0] == first[2]
    assert second[0] == first[1]


# -- backoff ----------------------------------------------------------------


def test_server_retry_delay_is_respected() -> None:
    inner = ScriptedEmbeddings(failures=1, error=TRANSIENT_ERROR + " Please retry in 1.5s.")
    wrapper, sleep = make_embeddings(inner, batch_delay=0.0, base_delay=9.0)

    wrapper.embed_documents(["text"])

    assert len(inner.calls) == 2
    assert sleep.waits == [2.5]  # 1.5s from the server plus 1s margin


def test_real_per_minute_error_is_retried_not_treated_as_quota() -> None:
    inner = ScriptedEmbeddings(failures=1, error=REAL_PER_MINUTE_ERROR)
    wrapper, sleep = make_embeddings(inner, batch_delay=0.0, base_delay=3.0)

    vectors = wrapper.embed_documents(["text"])

    assert vectors == [[4.0, 1.0]]
    assert len(inner.calls) == 2
    assert sleep.waits == [3.0]


def test_backoff_doubles_when_server_gives_no_delay() -> None:
    inner = ScriptedEmbeddings(failures=2)
    wrapper, sleep = make_embeddings(inner, base_delay=2.0, max_retries=4)

    wrapper.embed_documents(["text"])

    assert len(inner.calls) == 3
    assert sleep.waits == [2.0, 4.0]


def test_backoff_is_capped() -> None:
    inner = ScriptedEmbeddings(failures=3, error=TRANSIENT_ERROR + " Please retry in 500s.")
    wrapper, sleep = make_embeddings(inner, max_delay=30.0, max_retries=4)

    wrapper.embed_documents(["text"])

    assert sleep.waits == [30.0, 30.0, 30.0]


def test_retries_stop_at_max_retries() -> None:
    inner = ScriptedEmbeddings(failures=99)
    wrapper, _ = make_embeddings(inner, max_retries=3)

    with pytest.raises(RateLimitError) as info:
        wrapper.embed_documents(["text"])

    assert len(inner.calls) == 3
    assert "429" in str(info.value)
    assert "wait a minute" in str(info.value)


# -- quota ------------------------------------------------------------------


def test_daily_quota_error_is_not_retried() -> None:
    inner = ScriptedEmbeddings(failures=99, error=QUOTA_ERROR)
    wrapper, sleep = make_embeddings(inner, max_retries=5)

    with pytest.raises(QuotaExhaustedError) as info:
        wrapper.embed_documents(["text"])

    assert len(inner.calls) == 1
    assert sleep.waits == []
    assert "quota is used up" in str(info.value)
    assert "--strategy fixed" in str(info.value)


def test_unrelated_errors_are_raised_unchanged() -> None:
    class BrokenEmbeddings(ScriptedEmbeddings):
        def embed_documents(self, texts, **kwargs):
            raise ValueError("bad input")

    wrapper, _ = make_embeddings(BrokenEmbeddings())

    with pytest.raises(ValueError, match="bad input"):
        wrapper.embed_documents(["text"])


def test_invalid_batch_size_is_rejected() -> None:
    with pytest.raises(ValueError):
        BatchedEmbeddings(ScriptedEmbeddings(), batch_size=0)


# -- configuration ----------------------------------------------------------


def test_embedding_settings_come_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("GEMINI_EMBED_BATCH_SIZE", "25")
    monkeypatch.setenv("GEMINI_EMBED_BATCH_DELAY", "2.5")
    monkeypatch.setenv("GEMINI_EMBED_MAX_RETRIES", "6")

    embeddings = create_gemini_embeddings()

    assert isinstance(embeddings, BatchedEmbeddings)
    assert embeddings.batch_size == 25
    assert embeddings.batch_delay == 2.5
    assert embeddings.max_retries == 6


def test_explicit_settings_override_environment(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("GEMINI_EMBED_BATCH_SIZE", "25")

    embeddings = create_gemini_embeddings(batch_size=5, batch_delay=0.0)

    assert embeddings.batch_size == 5
    assert embeddings.batch_delay == 0.0


# -- pipeline behaviour -----------------------------------------------------


def semantic_pipeline(tmp_path: Path, embeddings, chunk_size: int = 100) -> IngestionPipeline:
    chunker = SemanticChunker(
        chunk_size=chunk_size,
        chunk_overlap=10,
        embeddings=embeddings,
        breakpoint_threshold_amount=90.0,
    )
    return IngestionPipeline(
        strategy="semantic",
        chunk_size=chunk_size,
        chunk_overlap=10,
        chunker=chunker,
        output_path=tmp_path / "out.jsonl",
        base_dir=tmp_path,
    )


def test_pipeline_reports_quota_error_without_switching_strategy(
    sample_tree: Path, tmp_path: Path
) -> None:
    inner = ScriptedEmbeddings(failures=99, error=QUOTA_ERROR)
    wrapper, _ = make_embeddings(inner, batch_delay=0.0)
    pipeline = semantic_pipeline(tmp_path, wrapper)

    summary = pipeline.run([sample_tree])

    assert summary.strategy == "semantic"
    assert summary.chunks_created == 0
    assert summary.chunks_written == 0
    assert summary.output_path is None
    assert not (tmp_path / "out.jsonl").exists()
    assert summary.errors and summary.errors[0]["path"] == "(semantic chunking)"
    assert summary.hints
    assert "no other strategy was used" in summary.hints[0].lower()
    assert "What to do next:" in summary.format_report()


def test_semantic_pipeline_finishes_with_mock_embeddings(
    sample_tree: Path, tmp_path: Path
) -> None:
    inner = ScriptedEmbeddings()
    wrapper, _ = make_embeddings(inner, batch_delay=0.0)
    pipeline = semantic_pipeline(tmp_path, wrapper)

    summary = pipeline.run([sample_tree])

    assert summary.errors == []
    assert summary.strategy == "semantic"
    assert summary.chunks_created > 0

    import json

    records = [
        json.loads(line)
        for line in (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert records
    assert all(record["strategy"] == "semantic" for record in records)


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "token", "markdown"])
def test_offline_strategies_need_no_api_key(
    strategy: str, sample_tree: Path, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    pipeline = IngestionPipeline(
        strategy=strategy,
        chunk_size=120,
        chunk_overlap=20,
        output_path=tmp_path / f"{strategy}.jsonl",
        base_dir=tmp_path,
    )
    summary = pipeline.run([sample_tree])

    assert summary.errors == []
    assert summary.chunks_created > 0
    assert summary.chunks_written == summary.chunks_created
    assert (tmp_path / f"{strategy}.jsonl").exists()


def test_semantic_chunker_reuses_one_embedding_wrapper(sample_tree: Path, tmp_path: Path) -> None:
    inner = ScriptedEmbeddings()
    wrapper, _ = make_embeddings(inner, batch_delay=0.0)
    pipeline = semantic_pipeline(tmp_path, wrapper)

    documents = pipeline.load([sample_tree]).documents
    chunker = pipeline.chunker
    chunker.split_documents(documents)
    calls_after_first_run = len(inner.calls)
    chunker.split_documents(documents)

    assert len(inner.calls) == calls_after_first_run
    assert chunker._splitter is not None


def test_semantic_document_without_headings_still_chunks() -> None:
    text = "Docker builds images. " * 30
    document = Document(page_content=text, metadata={"source": "plain.md"})
    chunker = SemanticChunker(
        chunk_size=120, chunk_overlap=10, embeddings=ScriptedEmbeddings()
    )

    chunks = chunker.split_documents([document])

    assert chunks
    assert all(chunk.metadata["strategy"] == "semantic" for chunk in chunks)
