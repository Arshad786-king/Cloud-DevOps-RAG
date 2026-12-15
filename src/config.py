"""Project paths, environment settings and defaults.

No secret is ever hardcoded. The Gemini API key is read from the
``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``) environment variable, optionally
loaded from a local ``.env`` file.

Semantic chunking is the only strategy that calls an external API. Its
embedding calls are paced by :class:`BatchedEmbeddings`:

* texts are cached, so the same sentence is never embedded twice;
* texts are sent in small batches with a delay between batches;
* temporary rate-limit errors (HTTP 429) are retried with exponential
  backoff, and the delay the server asks for is respected;
* an exhausted quota stops at once with a clear error.
"""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from src.common import (
    MissingAPIKeyError,
    QuotaExhaustedError,
    RateLimitError,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
DEFAULT_OUTPUT_FILE = OUTPUT_DIR / "chunks.jsonl"
ENV_FILE = BASE_DIR / ".env"

load_dotenv(dotenv_path=ENV_FILE, override=False)

STRATEGIES: tuple[str, ...] = (
    "fixed",
    "recursive",
    "token",
    "markdown",
    "semantic",
)
"""Names of the five supported chunking strategies."""

STRATEGY_LABELS: dict[str, str] = {
    "fixed": "Fixed-size chunking",
    "recursive": "Recursive character chunking",
    "token": "Token-based chunking",
    "markdown": "Markdown header chunking",
    "semantic": "Semantic chunking (Gemini embeddings)",
}

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100

DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-001"
DEFAULT_SEMANTIC_THRESHOLD_TYPE = "percentile"
DEFAULT_SEMANTIC_THRESHOLD_AMOUNT = 95.0

# Embedding request control. All values can be overridden with an
# environment variable or with a function argument.
DEFAULT_EMBED_BATCH_SIZE = 100
"""Texts per embedding request. Gemini accepts at most 100 per request."""

DEFAULT_EMBED_BATCH_DELAY = 1.0
"""Seconds to wait between two embedding requests."""

DEFAULT_EMBED_MAX_RETRIES = 4
"""Maximum attempts for one batch when the API returns a rate-limit error."""

DEFAULT_EMBED_BASE_DELAY = 5.0
"""First backoff wait in seconds when the server gives no retry delay."""

DEFAULT_EMBED_MAX_DELAY = 60.0
"""Upper bound for one backoff wait, in seconds."""

SUPPORTED_EXTENSIONS: tuple[str, ...] = (".pdf", ".txt", ".md", ".markdown")

logger = logging.getLogger(__name__)


def load_environment(env_file: Path | str = ENV_FILE) -> None:
    """Load variables from a ``.env`` file if it exists.

    Existing environment variables are never overwritten.
    """
    path = Path(env_file)
    if path.exists():
        load_dotenv(dotenv_path=path, override=False)


def get_gemini_api_key() -> str | None:
    """Return the Gemini API key from the environment, or ``None``."""
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if key is None:
        return None
    key = key.strip()
    return key or None


def has_gemini_api_key() -> bool:
    """Return ``True`` when a Gemini API key is configured."""
    return get_gemini_api_key() is not None


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        logger.warning("Ignoring %s=%r: not an integer.", name, raw)
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        logger.warning("Ignoring %s=%r: not a number.", name, raw)
        return default


# -- rate-limit detection ---------------------------------------------------

_RATE_LIMIT_MARKERS = ("429", "resource_exhausted", "rate limit", "quota")
_QUOTA_EXHAUSTED_PATTERN = re.compile(
    r"(per[\s_-]?day|daily\s+(quota|limit))",
    re.IGNORECASE,
)


def _is_rate_limit_error(exc: BaseException) -> bool:
    """Return ``True`` for a Gemini rate-limit (HTTP 429) error."""
    lowered = str(exc).lower()
    return any(marker in lowered for marker in _RATE_LIMIT_MARKERS)


def _is_quota_exhausted_error(exc: BaseException) -> bool:
    """Return ``True`` when the error says the quota is gone, not just busy.

    A per-minute limit is temporary: waiting helps. A per-day limit will not
    go away by retrying, so retries stop at once.

    The per-minute message also contains the words "quota exceeded" and
    "billing", so only the per-day markers are used here.
    """
    return bool(_QUOTA_EXHAUSTED_PATTERN.search(str(exc)))


def _retry_delay_seconds(exc: BaseException) -> float | None:
    """Read the server-suggested retry delay from an error message, if any."""
    message = str(exc)
    match = re.search(r"retry in ([\d.]+)s", message, re.IGNORECASE)
    if match:
        return float(match.group(1)) + 1.0
    match = re.search(r"seconds:\s*(\d+)", message)
    if match:
        return float(match.group(1)) + 1.0
    return None


QUOTA_EXHAUSTED_MESSAGE = (
    "Gemini says the embedding quota is used up. The free tier has a small "
    "daily limit. Nothing was retried, and semantic chunking did not finish. "
    "What you can do: wait for the quota to reset, use an API key with "
    "billing enabled, or chunk with an offline strategy "
    "(--strategy fixed, recursive, token or markdown)."
)

RATE_LIMIT_MESSAGE = (
    "Gemini kept returning HTTP 429 (rate limit) errors, so semantic "
    "chunking stopped. The free tier allows only a few embedding requests "
    "per minute. What you can do: wait a minute and run again, use a smaller "
    "--embed-batch-size or a larger --embed-batch-delay, or chunk with an "
    "offline strategy (--strategy fixed, recursive, token or markdown)."
)


class BatchedEmbeddings:
    """Pace Gemini embedding calls, cache results and retry temporary errors.

    Semantic chunking embeds many sentences in one go, which easily exceeds
    the free-tier request limit. This wrapper sends the texts in smaller
    batches, waits between requests and repeats a request only when the error
    looks temporary.

    Args:
        inner: A LangChain embeddings object with ``embed_documents`` and
            ``embed_query``.
        batch_size: Texts per request (1-100).
        batch_delay: Seconds to wait before each request after the first.
        max_retries: Maximum attempts for one batch.
        base_delay: First backoff wait when the server gives no delay.
        max_delay: Upper bound for one backoff wait.
        sleep: Sleep function. Tests inject a recorder instead of real waits.

    Raises:
        QuotaExhaustedError: When the quota is used up. No retry is tried.
        RateLimitError: When every attempt hit a temporary rate limit.
    """

    def __init__(
        self,
        inner,
        *,
        batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
        batch_delay: float = DEFAULT_EMBED_BATCH_DELAY,
        max_retries: int = DEFAULT_EMBED_MAX_RETRIES,
        base_delay: float = DEFAULT_EMBED_BASE_DELAY,
        max_delay: float = DEFAULT_EMBED_MAX_DELAY,
        sleep=time.sleep,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be 1 or greater")
        if batch_delay < 0:
            raise ValueError("batch_delay must be 0 or greater")
        if max_retries < 1:
            raise ValueError("max_retries must be 1 or greater")
        self.inner = inner
        self.batch_size = min(batch_size, 100)
        self.batch_delay = batch_delay
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._sleep = sleep
        self._cache: dict[str, list[float]] = {}
        self._request_count = 0
        logger.debug(
            "Batched embeddings ready (batch_size=%d, batch_delay=%.1fs, "
            "max_retries=%d)",
            self.batch_size,
            self.batch_delay,
            self.max_retries,
        )

    # -- public API --------------------------------------------------------

    def embed_documents(self, texts, **kwargs):
        """Embed texts in paced batches and reuse cached vectors."""
        texts = list(texts)
        pending: list[str] = []
        seen: set[str] = set()

        for text in texts:
            key = text or ""
            if key and key not in self._cache and key not in seen:
                seen.add(key)
                pending.append(key)

        for start in range(0, len(pending), self.batch_size):
            batch = pending[start : start + self.batch_size]
            vectors = self._embed_batch(batch, kwargs)
            for text, vector in zip(batch, vectors):
                self._cache[text] = list(vector)

        return [self._cache.get(text or "", []) for text in texts]

    def embed_query(self, text, **kwargs):
        """Embed one query, using the cache when possible."""
        key = text or ""
        if key and key in self._cache:
            return self._cache[key]
        vector = self._call_with_retry(self.inner.embed_query, text, kwargs)
        if key:
            self._cache[key] = list(vector)
        return vector

    # -- internals ---------------------------------------------------------

    def _embed_batch(self, batch: list[str], kwargs) -> list[list[float]]:
        return self._call_with_retry(self.inner.embed_documents, batch, kwargs)

    def _call_with_retry(self, func, texts, kwargs):
        for attempt in range(1, self.max_retries + 1):
            if self._request_count and self.batch_delay > 0:
                self._sleep(self.batch_delay)
            self._request_count += 1
            logger.debug(
                "Embedding request started (request=%d, attempt=%d/%d, texts=%d)",
                self._request_count,
                attempt,
                self.max_retries,
                len(texts) if hasattr(texts, "__len__") else 1,
            )

            try:
                return func(texts, **kwargs)
            except Exception as exc:
                if _is_quota_exhausted_error(exc):
                    logger.warning(
                        "Gemini quota error (no retry): %s", str(exc)[:500]
                    )
                    raise QuotaExhaustedError(QUOTA_EXHAUSTED_MESSAGE) from exc
                if not _is_rate_limit_error(exc):
                    raise
                if attempt == self.max_retries:
                    raise RateLimitError(RATE_LIMIT_MESSAGE) from exc

                server_delay = _retry_delay_seconds(exc)
                if server_delay is None:
                    wait = self.base_delay * (2 ** (attempt - 1))
                else:
                    wait = server_delay
                wait = min(wait, self.max_delay)
                logger.warning(
                    "Gemini rate limit (attempt %d/%d, request=%d). Waiting %.1fs.",
                    attempt,
                    self.max_retries,
                    self._request_count,
                    wait,
                )
                logger.debug("Retrying after temporary error: %s", str(exc)[:300])
                self._sleep(wait)

        raise RateLimitError(RATE_LIMIT_MESSAGE)  # pragma: no cover

    def __getattr__(self, name):
        return getattr(self.inner, name)


def create_gemini_embeddings(
    model: str | None = None,
    api_key: str | None = None,
    *,
    batch_size: int | None = None,
    batch_delay: float | None = None,
    max_retries: int | None = None,
    sleep=None,
):
    """Create a paced Gemini embedding model for semantic chunking.

    Args:
        model: Embedding model name. Defaults to ``GEMINI_EMBEDDING_MODEL``
            from the environment, then to ``models/gemini-embedding-001``.
        api_key: Explicit API key. Defaults to the environment variable.
        batch_size: Texts per request. Defaults to
            ``GEMINI_EMBED_BATCH_SIZE``, then 100.
        batch_delay: Seconds between requests. Defaults to
            ``GEMINI_EMBED_BATCH_DELAY``, then 1.0.
        max_retries: Attempts per batch. Defaults to
            ``GEMINI_EMBED_MAX_RETRIES``, then 4.
        sleep: Sleep function, for tests.

    Returns:
        A :class:`BatchedEmbeddings` instance.

    Raises:
        MissingAPIKeyError: If no API key is available, or if the optional
            Gemini integration is not installed.
    """
    resolved_key = api_key or get_gemini_api_key()
    if not resolved_key:
        raise MissingAPIKeyError(
            "Semantic chunking needs a Gemini API key. Set GEMINI_API_KEY in "
            "your .env file, or use one of the offline strategies: "
            "fixed, recursive, token or markdown."
        )

    resolved_model = (
        model
        or os.getenv("GEMINI_EMBEDDING_MODEL")
        or DEFAULT_EMBEDDING_MODEL
    )

    try:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise MissingAPIKeyError(
            "The langchain-google-genai package is not installed. Run "
            "`pip install -r requirements.txt` to enable semantic chunking."
        ) from exc

    inner = GoogleGenerativeAIEmbeddings(
        model=resolved_model,
        google_api_key=resolved_key,
    )
    return BatchedEmbeddings(
        inner,
        batch_size=(
            batch_size
            if batch_size is not None
            else _env_int("GEMINI_EMBED_BATCH_SIZE", DEFAULT_EMBED_BATCH_SIZE)
        ),
        batch_delay=(
            batch_delay
            if batch_delay is not None
            else _env_float("GEMINI_EMBED_BATCH_DELAY", DEFAULT_EMBED_BATCH_DELAY)
        ),
        max_retries=(
            max_retries
            if max_retries is not None
            else _env_int("GEMINI_EMBED_MAX_RETRIES", DEFAULT_EMBED_MAX_RETRIES)
        ),
        sleep=sleep or time.sleep,
    )


@dataclass(frozen=True)
class ChunkingConfig:
    """Validated chunking settings used by the CLI and the pipeline."""

    strategy: str = "recursive"
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    semantic_threshold_type: str = DEFAULT_SEMANTIC_THRESHOLD_TYPE
    semantic_threshold_amount: float = DEFAULT_SEMANTIC_THRESHOLD_AMOUNT

    def __post_init__(self) -> None:
        from src.common import validate_chunk_settings

        if self.strategy not in STRATEGIES:
            raise ValueError(
                f"Unknown strategy {self.strategy!r}. "
                f"Choose from: {', '.join(STRATEGIES)}"
            )
        validate_chunk_settings(self.chunk_size, self.chunk_overlap)


# ---------------------------------------------------------------------------
# Stage 2 settings: index, retrieval and answers
# ---------------------------------------------------------------------------

INDEX_DIR = BASE_DIR / "index"
"""Local ChromaDB folder. It is not committed to git."""

DEFAULT_COLLECTION = "cloud_devops"
"""ChromaDB collection that holds the Week 1 chunks."""

DEFAULT_TOP_K = 4
"""Default number of retrieved chunks per question (3-5 is a good range)."""

DEFAULT_MIN_SCORE = 0.35
"""Default minimum cosine similarity for a retrieved chunk.

A chunk below this score is not used as evidence. The answer model also has a
rule to refuse when the context is not enough, because embedding scores are
only a rough signal.
"""

DEFAULT_ANSWER_MODEL = "gemini-3.1-flash-lite"
"""Gemini model used for answer generation.

Gemini 2.5 Flash is no longer available to new API keys (the API returns
HTTP 404 for it). ``gemini-3.1-flash-lite`` is a small, fast model with its
own free-tier quota, and it answered the sample questions correctly. For
longer answers, set ``GEMINI_ANSWER_MODEL=gemini-3.5-flash`` in ``.env``.
"""

MAX_QUESTION_LENGTH = 1000
"""Longest accepted question, in characters."""
