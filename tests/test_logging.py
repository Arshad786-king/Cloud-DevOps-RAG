"""Tests for logging setup, secret redaction and stage timing."""

from __future__ import annotations

import logging
from io import StringIO

import pytest

from src import logging_utils
from src.logging_utils import (
    REDACTED,
    LOGGER_NAME,
    SecretRedactionFilter,
    Timings,
    configure_logging,
    format_context,
    get_logger,
    redact_secrets,
    reset_logging,
    resolve_level,
    timed,
)


@pytest.fixture(autouse=True)
def clean_logging():
    """Remove the project handler before and after each test."""
    reset_logging()
    yield
    reset_logging()


# -- configuration ----------------------------------------------------------


def stream_handlers(logger: logging.Logger) -> list[logging.Handler]:
    """Return the handlers this project added (not pytest's own handler)."""
    return [
        handler
        for handler in logger.handlers
        if type(handler) is logging.StreamHandler
    ]


def test_configure_logging_adds_one_handler() -> None:
    configure_logging("DEBUG")
    configure_logging("DEBUG")

    project_logger = logging.getLogger(LOGGER_NAME)
    assert len(stream_handlers(project_logger)) == 1
    assert project_logger.handlers.count(logging_utils._handler) == 1
    assert project_logger.level == logging.DEBUG
    assert project_logger.propagate is False


def test_configure_logging_can_change_the_level() -> None:
    configure_logging("DEBUG")
    first_handler = logging_utils._handler
    configure_logging("ERROR")

    project_logger = logging.getLogger(LOGGER_NAME)
    assert len(stream_handlers(project_logger)) == 1
    assert logging_utils._handler is first_handler
    assert project_logger.level == logging.ERROR


def test_configure_logging_force_replaces_the_handler() -> None:
    configure_logging("INFO")
    first = logging_utils._handler
    configure_logging("INFO", force=True)
    second = logging_utils._handler

    assert first is not second
    project_logger = logging.getLogger(LOGGER_NAME)
    assert len(stream_handlers(project_logger)) == 1
    assert first not in project_logger.handlers


def test_messages_reach_the_configured_stream() -> None:
    stream = StringIO()
    configure_logging("INFO", stream=stream, force=True)

    get_logger("tests").info("Pipeline ready")

    output = stream.getvalue()
    assert "Pipeline ready" in output
    assert "INFO" in output


def test_get_logger_uses_the_project_namespace() -> None:
    assert get_logger("loaders").name == "src.loaders"
    assert get_logger("src.ingestion").name == "src.ingestion"
    assert get_logger("src").name == "src"


def test_child_logger_reaches_the_project_handler() -> None:
    stream = StringIO()
    configure_logging("DEBUG", stream=stream, force=True)

    get_logger("chunking").debug("chunking detail")

    assert "chunking detail" in stream.getvalue()


def test_invalid_level_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown log level"):
        resolve_level("LOUD")


def test_level_comes_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("RAG_LOG_LEVEL", "INFO")
    assert resolve_level(None) == logging.INFO


# -- redaction --------------------------------------------------------------


def test_google_api_key_is_redacted() -> None:
    message = "Calling Gemini with AIzaSyD-1234567890abcdefghijklmnop"
    cleaned = redact_secrets(message)

    assert "AIza" not in cleaned
    assert REDACTED in cleaned


def test_key_value_pairs_are_redacted() -> None:
    assert "abc123" not in redact_secrets("GEMINI_API_KEY=abc123")
    assert "tok_9" not in redact_secrets("Authorization: Bearer tok_9")
    assert "sk-abcdefghijklmnop1234" not in redact_secrets(
        "key sk-abcdefghijklmnop1234 loaded"
    )


def test_plain_messages_stay_unchanged() -> None:
    message = "Loaded 3 documents from data/cloud"
    assert redact_secrets(message) == message


def test_filter_redacts_message_arguments() -> None:
    stream = StringIO()
    configure_logging("INFO", stream=stream, force=True)

    get_logger("tests").info("key is %s", "AIzaSyD-1234567890abcdefghij")

    output = stream.getvalue()
    assert "AIza" not in output
    assert REDACTED in output


def test_filter_handles_records_directly() -> None:
    record = logging.LogRecord(
        "src.tests",
        logging.WARNING,
        __file__,
        1,
        "token=%s",
        ("secret-value",),
        None,
    )
    SecretRedactionFilter().filter(record)

    assert "secret-value" not in record.getMessage()


# -- timing and context -----------------------------------------------------


def test_timed_measures_and_logs() -> None:
    stream = StringIO()
    configure_logging("DEBUG", stream=stream, force=True)

    with timed(get_logger("tests"), "Chunking", source="docker.md") as timer:
        pass

    output = stream.getvalue()
    assert "Chunking finished in" in output
    assert "source=docker.md" in output
    assert timer.elapsed_ms >= 0


def test_timings_collect_stages() -> None:
    timings = Timings()
    with timings.stage("load"):
        pass
    with timings.stage("load"):
        pass
    with timings.stage("chunk"):
        pass

    values = timings.as_dict()
    assert set(values) == {"load", "chunk"}
    assert values["load"] >= 0
    assert timings.total() >= values["load"]


def test_format_context_skips_none() -> None:
    assert format_context(source="a.md", chunks=3) == " (source=a.md, chunks=3)"
    assert format_context(source=None) == ""
    assert format_context() == ""
