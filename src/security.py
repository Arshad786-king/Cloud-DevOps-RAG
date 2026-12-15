"""Input validation and filesystem safety for the ingestion pipeline.

The pipeline reads files from disk, so every path is checked before a single
byte is read:

* the extension must be on the allowlist;
* the file must stay inside an approved root folder (no ``..``, no absolute
  path outside, no symlink that points outside);
* the file size must be under the configured limit.

Only the standard library is used. No new dependency is required.

Typical use::

    from src.security import ensure_within_roots, enforce_file_size

    path = ensure_within_roots("data/cloud/aws.md", ["data/cloud"])
    enforce_file_size(path, 50 * 1024 * 1024)
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Iterable, Sequence

from src.common import PipelineError, UnsupportedFileTypeError

logger = logging.getLogger(__name__)

DEFAULT_MAX_FILE_BYTES = 50 * 1024 * 1024
"""Default upper limit for one input file (50 MB)."""

MAX_FILE_BYTES_ENV = "RAG_MAX_FILE_BYTES"
"""Environment variable that overrides :data:`DEFAULT_MAX_FILE_BYTES`."""

ALLOWED_EXTENSIONS: tuple[str, ...] = (".pdf", ".txt", ".md", ".markdown")
"""Extensions the loaders may read. Scripts and archives are never read."""

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_SECRET_NAME_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_PASSWD")


class SecurityError(PipelineError):
    """Base class for input-validation failures."""


class PathTraversalError(SecurityError):
    """Raised when a path points outside the approved input folders."""


class FileTooLargeError(SecurityError):
    """Raised when a file is larger than the configured limit."""


class EmptyFileError(SecurityError):
    """Raised when a file has no readable content."""


def max_file_bytes_from_env(default: int = DEFAULT_MAX_FILE_BYTES) -> int:
    """Return the file-size limit from ``RAG_MAX_FILE_BYTES``, or ``default``.

    A value of ``0`` disables the limit. Invalid values are ignored with a
    warning, so a typo cannot silently remove the limit.
    """
    raw = os.getenv(MAX_FILE_BYTES_ENV)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        logger.warning(
            "Ignoring %s=%r: not a whole number. Using %d bytes.",
            MAX_FILE_BYTES_ENV,
            raw,
            default,
        )
        return default
    if value < 0:
        logger.warning(
            "Ignoring negative %s=%d. Using %d bytes.",
            MAX_FILE_BYTES_ENV,
            value,
            default,
        )
        return default
    return value


def is_allowed_extension(path: Path | str) -> bool:
    """Return ``True`` when the file extension is on the allowlist."""
    return Path(path).suffix.lower() in ALLOWED_EXTENSIONS


def safe_filename(path: Path | str) -> str:
    """Return a safe display name for logs and error messages.

    The directory part is dropped and control characters are removed, so a
    crafted file name cannot break a log line or a terminal.
    """
    name = Path(str(path)).name or "unknown"
    return _CONTROL_CHARS.sub("_", name)


def is_secret_env_name(name: str) -> bool:
    """Return ``True`` when an environment variable name looks sensitive."""
    upper = name.upper()
    return any(upper.endswith(suffix) for suffix in _SECRET_NAME_SUFFIXES)


def _resolved_roots(roots: Iterable[Path | str]) -> list[Path]:
    resolved: list[Path] = []
    for root in roots:
        candidate = Path(root).expanduser()
        try:
            resolved.append(candidate.resolve(strict=False))
        except OSError:  # pragma: no cover - unusual filesystem error
            logger.warning("Could not resolve approved root: %s", safe_filename(root))
    return resolved


def ensure_within_roots(
    path: Path | str,
    roots: Sequence[Path | str] | None,
) -> Path:
    """Resolve ``path`` and check that it stays inside one approved root.

    Args:
        path: File or folder to check.
        roots: Approved folders. ``None`` or empty means "no restriction";
            callers that accept user input should always pass roots.

    Returns:
        The resolved path.

    Raises:
        PathTraversalError: If the path is outside every approved root.
    """
    resolved = Path(path).expanduser().resolve(strict=False)
    if not roots:
        return resolved

    resolved_roots = _resolved_roots(roots)
    for root in resolved_roots:
        if resolved == root or root in resolved.parents:
            return resolved

    raise PathTraversalError(
        f"Refusing to read {safe_filename(resolved)}: it is outside the "
        f"approved input folders ({', '.join(str(root) for root in resolved_roots)})."
    )


def enforce_file_size(path: Path | str, max_bytes: int | None) -> int:
    """Check that ``path`` is not larger than ``max_bytes``.

    Args:
        path: Existing file.
        max_bytes: Limit in bytes. ``None`` or ``0`` disables the check.

    Returns:
        The file size in bytes.

    Raises:
        FileTooLargeError: If the file is too large.
    """
    size = Path(path).stat().st_size
    if not max_bytes:
        return size
    if size > max_bytes:
        raise FileTooLargeError(
            f"File {safe_filename(path)} is {size / 1024 / 1024:.2f} MB, "
            f"above the {max_bytes / 1024 / 1024:.2f} MB limit. "
            "Split the file, or raise RAG_MAX_FILE_BYTES."
        )
    return size


def validate_input_file(
    path: Path | str,
    *,
    roots: Sequence[Path | str] | None = None,
    max_bytes: int | None = None,
) -> Path:
    """Validate one input file and return its resolved path.

    Args:
        path: File to check.
        roots: Approved folders (see :func:`ensure_within_roots`).
        max_bytes: Size limit in bytes (see :func:`enforce_file_size`).

    Returns:
        The resolved file path.

    Raises:
        FileNotFoundError: If the file does not exist.
        IsADirectoryError: If the path is a directory.
        PathTraversalError: If the path is outside the approved folders.
        UnsupportedFileTypeError: If the extension is not allowed.
        FileTooLargeError: If the file is too large.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    if file_path.is_dir():
        raise IsADirectoryError(f"Expected a file, got a directory: {file_path}")

    resolved = ensure_within_roots(file_path, roots)

    extension = resolved.suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type {extension or '(none)'}: "
            f"{safe_filename(resolved)}. "
            f"Supported types: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    enforce_file_size(resolved, max_bytes)
    return resolved


__all__ = [
    "ALLOWED_EXTENSIONS",
    "DEFAULT_MAX_FILE_BYTES",
    "EmptyFileError",
    "FileTooLargeError",
    "MAX_FILE_BYTES_ENV",
    "PathTraversalError",
    "SecurityError",
    "enforce_file_size",
    "ensure_within_roots",
    "is_allowed_extension",
    "is_secret_env_name",
    "max_file_bytes_from_env",
    "safe_filename",
    "validate_input_file",
]
