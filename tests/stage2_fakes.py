"""Fakes for Stage 2 tests.

No test calls Gemini. The embedding and chat model objects below are small,
deterministic stand-ins.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

_WORD_RE = re.compile(r"[a-z0-9]+")


class HashEmbeddings(Embeddings):
    """Deterministic bag-of-words embeddings, one hashed bucket per word.

    Similar texts share words, so their cosine similarity is high. Unrelated
    texts share almost no words, so their similarity is near zero.
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim
        self.document_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for word in _WORD_RE.findall((text or "").lower()):
            bucket = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16) % self.dim
            vector[bucket] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]

    def embed_documents(self, texts: Sequence[str], **kwargs: Any) -> list[list[float]]:
        self.document_calls.append(list(texts))
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        self.query_calls.append(text)
        return self._embed(text)


class FailingEmbeddings(HashEmbeddings):
    """Embeddings that can fail on purpose (quota or a partial result)."""

    def __init__(self, error: Exception | None = None, short_result: bool = False) -> None:
        super().__init__()
        self.error = error
        self.short_result = short_result

    def embed_documents(self, texts: Sequence[str], **kwargs: Any) -> list[list[float]]:
        if self.error is not None:
            raise self.error
        if self.short_result:
            self.document_calls.append(list(texts))
            return []
        return super().embed_documents(texts)


class FakeLLM:
    """A chat model stand-in that records prompts and returns a fixed reply."""

    def __init__(self, reply: str = "A short grounded answer. [1]", error: Exception | None = None) -> None:
        self.reply = reply
        self.error = error
        self.prompts: list[str] = []

    def invoke(self, prompt: str) -> AIMessage:
        self.prompts.append(prompt)
        if self.error is not None:
            raise self.error
        return AIMessage(content=self.reply)


def chunk_record(
    chunk_id: str,
    text: str,
    *,
    source: str = "docker.md",
    category: str = "devops",
    heading: str = "Docker Basics > Containers",
    source_path: str | None = None,
    chunk_index: int = 0,
    strategy: str = "markdown",
    page: int | None = None,
) -> dict[str, Any]:
    """Build one record in the same shape as ``output/chunks.jsonl``."""
    metadata: dict[str, Any] = {
        "source": source,
        "source_path": source_path or f"data/{category}/{source}",
        "file_type": "markdown",
        "category": category,
        "heading_path": heading,
        "section_title": heading.split(" > ")[-1],
        "chunk_id": chunk_id,
        "chunk_index": chunk_index,
        "strategy": strategy,
    }
    if page is not None:
        metadata["page"] = page
    record: dict[str, Any] = {
        "chunk_id": chunk_id,
        "chunk_index": chunk_index,
        "strategy": strategy,
        "source": source,
        "source_path": metadata["source_path"],
        "file_type": "markdown",
        "category": category,
        "chunk_length": len(text),
        "text": text,
        "metadata": metadata,
        "heading_path": heading,
    }
    if page is not None:
        record["page"] = page
    return record


def write_chunks(path: Path, records: Iterable[dict[str, Any]]) -> Path:
    """Write records as JSONL and return the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


SAMPLE_CHUNKS = [
    chunk_record(
        "docker::0000",
        "A Docker container is a running process built from a Docker image. "
        "The image holds the application and its libraries. "
        "Use docker run to start a container and docker ps to list them.",
        source="docker.md",
        category="devops",
        heading="Docker Basics > Containers",
    ),
    chunk_record(
        "kubernetes::0000",
        "Kubernetes is a container orchestration platform. A pod is the smallest "
        "unit. A deployment keeps the wanted number of pods running. "
        "Use kubectl get pods to list pods in a namespace.",
        source="kubernetes.md",
        category="devops",
        heading="Kubernetes Basics > Objects > Pod",
    ),
    chunk_record(
        "aws_ec2::0000",
        "Amazon EC2 gives virtual servers in the cloud. An instance is one server. "
        "An AMI is the template used to start an instance. A security group is a "
        "virtual firewall for the instance.",
        source="aws_services.md",
        category="cloud",
        heading="Core AWS Services > Amazon EC2",
    ),
    chunk_record(
        "linux::0000",
        "Linux file permissions use three groups: user, group and others. "
        "The chmod command changes permissions, for example chmod 644 file.txt. "
        "Read is 4, write is 2 and execute is 1.",
        source="linux_commands.md",
        category="devops",
        heading="Linux Basics > File permissions",
    ),
]
