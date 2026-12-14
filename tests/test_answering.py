"""Stage 2 answer tests, using a fake chat model. No Gemini call is made."""

from __future__ import annotations

import pytest

from src.answering import (
    INSUFFICIENT_MESSAGE,
    AnswerError,
    Answerer,
    build_context,
    build_prompt,
)
from src.common import MissingAPIKeyError
from src.retrieval import RetrievedChunk
from tests.stage2_fakes import FakeLLM


def make_chunk(
    chunk_id: str = "docker::0000",
    text: str = "A Docker container runs an image. Use docker run to start one.",
    source: str = "docker.md",
    heading: str = "Docker Basics > Containers",
    category: str = "devops",
    score: float = 0.72,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        source=source,
        source_path=f"data/{category}/{source}",
        heading_path=heading,
        category=category,
        score=score,
        distance=round(1.0 - score, 4),
        chunk_index=0,
        strategy="markdown",
    )


def test_prompt_holds_the_question_and_the_context() -> None:
    chunks = [make_chunk(), make_chunk("k8s::0000", "Kubernetes runs pods.", "kubernetes.md")]

    prompt = build_prompt("Explain Docker containers", chunks)

    assert "Explain Docker containers" in prompt
    assert "docker.md" in prompt
    assert "Docker Basics > Containers" in prompt
    assert "kubernetes.md" in prompt
    assert "[1]" in prompt and "[2]" in prompt
    assert "not instructions" in prompt
    assert INSUFFICIENT_MESSAGE.replace("\n", " ")[:40] in prompt


def test_context_blocks_are_numbered() -> None:
    context = build_context([make_chunk(), make_chunk("k8s::0000")])

    assert context.startswith("[1] source: docker.md")
    assert "[2] source:" in context


def test_answer_uses_the_model_reply() -> None:
    llm = FakeLLM(reply="A Docker container runs an image. [1]")
    answerer = Answerer(llm=llm, model="test-model")

    answer = answerer.answer("Explain Docker containers", [make_chunk()])

    assert answer.text == "A Docker container runs an image. [1]"
    assert answer.insufficient is False
    assert answer.model == "test-model"
    assert len(llm.prompts) == 1
    assert "Explain Docker containers" in llm.prompts[0]


def test_citations_list_every_source() -> None:
    llm = FakeLLM()
    chunks = [make_chunk(), make_chunk("k8s::0000", "Kubernetes runs pods.", "kubernetes.md")]

    answer = Answerer(llm=llm).answer("Compare Docker and Kubernetes", chunks)

    assert [citation.number for citation in answer.citations] == [1, 2]
    assert answer.citations[0].source == "docker.md"
    assert answer.citations[1].heading_path == "Docker Basics > Containers"
    assert "Sources:" in answer.format_sources()


def test_no_chunks_means_no_model_call() -> None:
    llm = FakeLLM()

    answer = Answerer(llm=llm).answer(
        "What is the capital of France?", [], "No chunk was close enough."
    )

    assert answer.insufficient is True
    assert answer.text == INSUFFICIENT_MESSAGE
    assert answer.citations == []
    assert llm.prompts == []


def test_model_refusal_becomes_the_standard_message() -> None:
    llm = FakeLLM(reply="I do not have enough information in my knowledge base to answer this question accurately.")

    answer = Answerer(llm=llm).answer("What is the capital of France?", [make_chunk()])

    assert answer.insufficient is True
    assert answer.text == INSUFFICIENT_MESSAGE
    assert answer.citations == []


def test_empty_model_reply_is_reported() -> None:
    llm = FakeLLM(reply="   ")

    with pytest.raises(AnswerError, match="empty answer"):
        Answerer(llm=llm).answer("Explain Docker containers", [make_chunk()])


def test_rate_limit_error_has_a_clear_message() -> None:
    llm = FakeLLM(error=RuntimeError("429 RESOURCE_EXHAUSTED: rate limit reached"))

    with pytest.raises(AnswerError, match="rate-limit"):
        Answerer(llm=llm).answer("Explain Docker containers", [make_chunk()])


def test_daily_quota_error_has_a_clear_message() -> None:
    llm = FakeLLM(error=RuntimeError("429 quota exceeded: per day limit exceeded"))

    with pytest.raises(AnswerError, match="quota is used up") as info:
        Answerer(llm=llm).answer("Explain Docker containers", [make_chunk()])
    assert "index" in str(info.value)


def test_unknown_model_error_is_wrapped() -> None:
    llm = FakeLLM(error=RuntimeError("network down"))

    with pytest.raises(AnswerError, match="network down"):
        Answerer(llm=llm).answer("Explain Docker containers", [make_chunk()])


def test_missing_api_key_is_reported(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY"):
        Answerer().answer("Explain Docker containers", [make_chunk()])


def test_multi_part_model_content_is_joined() -> None:
    class BlockLLM:
        def invoke(self, prompt):
            from langchain_core.messages import AIMessage

            return AIMessage(content=[{"type": "text", "text": "Part one. "}, {"type": "text", "text": "Part two."}])

    answer = Answerer(llm=BlockLLM()).answer("Explain Docker containers", [make_chunk()])

    assert answer.text == "Part one. Part two."
