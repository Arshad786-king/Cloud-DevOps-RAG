"""Professional logging setup, secret redaction and stage timing helpers.

The pipeline uses the standard :mod:`logging` library only.

Design rules:

* one stream handler on the ``src`` logger, so importing a module never adds
  a second handler and never duplicates a line;
* every log line carries the module name, the event and its context
  (file, strategy, chunk count, duration);
* API keys and other secrets are removed by :class:`SecretRedactionFilter`
  before a record leaves the process;
* document text is never logged in full. Use :func:`src.common.preview` if a
  short excerpt is needed at ``DEBUG`` level.

Typical use::

    from src.logging_utils import configure_logging

    configure_logging("INFO")          # once, in the CLI entry point
"""

from __future__ import annotations

import logging
import os
import re
import sys
import time
from contextlib import contextmanager
from typing import Any, Iterator

LOGGER_NAME = "src"
"""Parent logger for every project module (``src.loaders``, ``src.chunking``...)."""

LOG_LEVELS: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")

LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

LOG_LEVEL_ENV = "RAG_LOG_LEVEL"
"""Environment variable that sets the default log level."""

REDACTED = "[redacted]"

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Google API keys (Gemini, Maps, ...)
    re.compile(r"AIza[0-9A-Za-z_\-]{10,}"),
    # key=value / key: value pairs for common secret names
    re.compile(
        r"(?i)\b([A-Z0-9_]*(?:API_KEY|TOKEN|SECRET|PASSWORD)[A-Z0-9_]*\s*[=:]\s*)"
        r"([^\s,;'\")}]+)"
    ),
    # Authorization: Bearer <token>
    re.compile(r"(?i)(authorization\s*:\s*bearer\s+)(\S+)"),
    # OpenAI-style keys, in case another provider is added later
    re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"),
)

_QUIET_LOGGERS: tuple[str, ...] = (
    "httpx",
    "httpcore",
    "urllib3",
    "chromadb",
    "chromadb.telemetry",
    "asyncio",
)

logger = logging.getLogger(__name__)

_handler: logging.Handler | None = None
_handler_level: int = logging.WARNING


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------


def redact_secrets(message: str) -> str:
    """Return ``message`` with API keys and tokens replaced by a marker.

    Args:
        message: Text that may contain a secret.

    Returns:
        The text with every detected secret replaced by ``[redacted]``.
    """
    if not message:
        return message

    redacted = _SECRET_PATTERNS[0].sub(REDACTED, message)
    redacted = _SECRET_PATTERNS[1].sub(rf"\1{REDACTED}", redacted)
    redacted = _SECRET_PATTERNS[2].sub(rf"\1{REDACTED}", redacted)
    redacted = _SECRET_PATTERNS[3].sub(REDACTED, redacted)
    return redacted


class SecretRedactionFilter(logging.Filter):
    """Remove API keys and tokens from log records.

    Both the message template and its arguments are covered, so a secret
    passed as a formatting argument is also removed.
    """

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: D102
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - broken format string
            return True
        cleaned = redact_secrets(message)
        if cleaned != message:
            record.msg = cleaned
            record.args = ()
        return True


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def resolve_level(level: str | int | None) -> int:
    """Convert a level name or number into a :mod:`logging` level.

    Args:
        level: ``"DEBUG"``, ``"INFO"``, ... or a numeric level. ``None``
            reads ``RAG_LOG_LEVEL`` and falls back to ``WARNING``.

    Raises:
        ValueError: If the name is not a known level.
    """
    if level is None:
        level = os.getenv(LOG_LEVEL_ENV) or "WARNING"
    if isinstance(level, int):
        return level
    name = str(level).strip().upper()
    if name not in LOG_LEVELS:
        raise ValueError(
            f"Unknown log level {level!r}. Choose from: {', '.join(LOG_LEVELS)}"
        )
    return getattr(logging, name)


def configure_logging(
    level: str | int | None = None,
    *,
    stream: Any | None = None,
    force: bool = False,
) -> logging.Logger:
    """Configure the project logger once.

    Calling this function again only changes the level; it never adds a second
    handler, so lines are not duplicated.

    Args:
        level: Log level name or number. Defaults to ``RAG_LOG_LEVEL``, then
            ``WARNING``.
        stream: Output stream. Defaults to ``sys.stderr``.
        force: Replace the existing handler. Used by tests.

    Returns:
        The configured ``src`` logger.
    """
    global _handler, _handler_level

    resolved = resolve_level(level)
    project_logger = logging.getLogger(LOGGER_NAME)
    project_logger.propagate = False

    if _handler is not None and not force:
        _handler.setLevel(resolved)
        _handler_level = resolved
        project_logger.setLevel(resolved)
        return project_logger

    if _handler is not None:
        project_logger.removeHandler(_handler)
        _handler.close()
        _handler = None

    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    handler.setLevel(resolved)
    handler.addFilter(SecretRedactionFilter())
    project_logger.addHandler(handler)
    project_logger.setLevel(resolved)

    _handler = handler
    _handler_level = resolved

    for name in _QUIET_LOGGERS:
        logging.getLogger(name).setLevel(max(resolved, logging.WARNING))

    return project_logger


def reset_logging() -> None:
    """Remove the project handler. Intended for tests only."""
    global _handler, _handler_level

    project_logger = logging.getLogger(LOGGER_NAME)
    if _handler is not None:
        project_logger.removeHandler(_handler)
        _handler.close()
        _handler = None
    _handler_level = logging.WARNING


def get_logger(name: str) -> logging.Logger:
    """Return a logger that reports through the project handler.

    Module names are normalized: ``__name__ == "src.loaders"`` stays as it is,
    a bare ``"loaders"`` becomes ``"src.loaders"``.
    """
    if name == LOGGER_NAME or name.startswith(LOGGER_NAME + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{LOGGER_NAME}.{name}")


# ---------------------------------------------------------------------------
# Context formatting
# ---------------------------------------------------------------------------


def format_context(**fields: Any) -> str:
    """Format keyword fields as ``(key=value, key=value)``.

    ``None`` values are skipped so the line stays short.
    """
    parts = [f"{key}={value}" for key, value in fields.items() if value is not None]
    return f" ({', '.join(parts)})" if parts else ""


def log_event(
    target: logging.Logger,
    level: int,
    event: str,
    **fields: Any,
) -> None:
    """Log ``event`` with a formatted context block at ``level``."""
    target.log(level, "%s%s", event, format_context(**fields))


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


class Timer:
    """A simple stopwatch. ``elapsed`` is in seconds."""

    __slots__ = ("started", "elapsed")

    def __init__(self) -> None:
        self.started = time.perf_counter()
        self.elapsed = 0.0

    @property
    def elapsed_ms(self) -> float:
        """Elapsed time in milliseconds."""
        return self.elapsed * 1000


@contextmanager
def timed(
    target: logging.Logger,
    event: str,
    *,
    level: int = logging.DEBUG,
    **fields: Any,
) -> Iterator[Timer]:
    """Measure a block and log its duration when it ends.

    The block always logs, also when it raises, so a failure still shows how
    long it took.

    Example:
        >>> with timed(logger, "Chunking", document="docker.md") as timer:
        ...     chunks = chunker.split_documents([doc])
        >>> timer.elapsed_ms > 0
        True
    """
    timer = Timer()
    try:
        yield timer
    finally:
        timer.elapsed = time.perf_counter() - timer.started
        target.log(
            level,
            "%s finished in %.1f ms%s",
            event,
            timer.elapsed_ms,
            format_context(**fields),
        )


class Timings:
    """Collect the duration of named stages.

    Example:
        >>> timings = Timings()
        >>> with timings.stage("load"):
        ...     pass
        >>> sorted(timings.as_dict())
        ['load']
    """

    def __init__(self) -> None:
        self._values: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str) -> Iterator[Timer]:
        """Time one named stage and store the result in seconds."""
        timer = Timer()
        try:
            yield timer
        finally:
            timer.elapsed = time.perf_counter() - timer.started
            self._values[name] = self._values.get(name, 0.0) + timer.elapsed

    def as_dict(self, *, digits: int = 4) -> dict[str, float]:
        """Return ``{stage: seconds}`` rounded to ``digits`` decimals."""
        return {name: round(value, digits) for name, value in self._values.items()}

    def total(self) -> float:
        """Total time of all stages, in seconds."""
        return sum(self._values.values())


__all__ = [
    "LOG_FORMAT",
    "LOG_LEVELS",
    "LOGGER_NAME",
    "REDACTED",
    "SecretRedactionFilter",
    "Timer",
    "Timings",
    "configure_logging",
    "format_context",
    "get_logger",
    "log_event",
    "redact_secrets",
    "reset_logging",
    "resolve_level",
    "timed",
]
