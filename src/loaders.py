"""Document loaders for PDF, TXT and Markdown files.

Every loader returns LangChain ``Document`` objects with metadata:

* ``source``      - file name (for example ``docker.md``)
* ``source_path`` - path relative to the loaded root (or absolute)
* ``file_type``   - ``pdf``, ``text`` or ``markdown``
* ``category``    - ``cloud``, ``devops`` or the parent folder name
* ``page``        - 1-based page number (PDF only)
* ``title``       - first Markdown heading (Markdown only)

Broken input never stops a folder load. Each failure is collected in a
:class:`LoadReport` together with its reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from langchain_core.documents import Document

from src.common import (
    CorruptedDocumentError,
    PipelineError,
    UnsupportedFileTypeError,
)

EXTENSION_TYPES: dict[str, str] = {
    ".pdf": "pdf",
    ".txt": "text",
    ".md": "markdown",
    ".markdown": "markdown",
}

KNOWN_CATEGORIES = ("cloud", "devops")


@dataclass
class LoadError:
    """A file that could not be loaded, with the reason."""

    path: str
    reason: str

    def as_dict(self) -> dict[str, str]:
        return {"path": self.path, "reason": self.reason}


@dataclass
class LoadReport:
    """Result of loading one or more files or folders."""

    documents: list[Document] = field(default_factory=list)
    errors: list[LoadError] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    @property
    def file_count(self) -> int:
        """Number of distinct files that produced at least one document."""
        return len({doc.metadata.get("source_path") for doc in self.documents})

    def merge(self, other: "LoadReport") -> "LoadReport":
        """Add another report's results to this one and return ``self``."""
        self.documents.extend(other.documents)
        self.errors.extend(other.errors)
        self.skipped.extend(other.skipped)
        return self

    def summary(self) -> dict[str, object]:
        return {
            "files_loaded": self.file_count,
            "documents": len(self.documents),
            "errors": [error.as_dict() for error in self.errors],
            "skipped": list(self.skipped),
        }


def infer_category(path: Path) -> str:
    """Infer a document category from the parent folder name."""
    parent = path.parent.name.lower()
    if parent in KNOWN_CATEGORIES:
        return parent
    return "general"


def _first_heading(text: str) -> str | None:
    """Return the first Markdown heading in ``text`` without its ``#`` marks."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            title = stripped.lstrip("#").strip()
            if title:
                return title
    return None


class DocumentLoader:
    """Load documents from files and folders.

    Args:
        base_dir: Root used to store relative ``source_path`` metadata.
            Defaults to the current working directory.
        recursive: Search subfolders when loading a directory.
        categories: Category names to accept when loading a directory.
            Empty means "use the parent folder name".
    """

    def __init__(self, base_dir: Path | str | None = None, recursive: bool = True):
        self.base_dir = Path(base_dir).resolve() if base_dir else Path.cwd().resolve()
        self.recursive = recursive

    # -- single file -------------------------------------------------------

    def load_file(
        self,
        path: Path | str,
        category: str | None = None,
    ) -> list[Document]:
        """Load one file and return its documents.

        Args:
            path: Path to a ``.pdf``, ``.txt``, ``.md`` or ``.markdown`` file.
            category: Override for the inferred category.

        Returns:
            A list of documents. An empty file returns an empty list.

        Raises:
            FileNotFoundError: If the file does not exist.
            IsADirectoryError: If the path is a directory.
            UnsupportedFileTypeError: If the extension is not supported.
            CorruptedDocumentError: If the file cannot be parsed.
        """
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        if file_path.is_dir():
            raise IsADirectoryError(f"Expected a file, got a directory: {file_path}")

        extension = file_path.suffix.lower()
        file_type = EXTENSION_TYPES.get(extension)
        if file_type is None:
            raise UnsupportedFileTypeError(
                f"Unsupported file type {extension or '(none)'}: {file_path.name}. "
                f"Supported types: {', '.join(sorted(EXTENSION_TYPES))}"
            )

        metadata = self._base_metadata(file_path, file_type, category)

        if file_type == "pdf":
            documents = self._load_pdf(file_path, metadata)
        else:
            documents = self._load_text(file_path, file_type, metadata)

        return documents

    # -- multiple files and folders ---------------------------------------

    def load_directory(
        self,
        directory: Path | str,
        category: str | None = None,
    ) -> LoadReport:
        """Load every supported file in a directory.

        Unsupported and broken files are reported, not raised.
        """
        directory_path = Path(directory)
        report = LoadReport()
        if not directory_path.exists():
            report.errors.append(
                LoadError(str(directory_path), "directory not found")
            )
            return report
        if not directory_path.is_dir():
            report.errors.append(LoadError(str(directory_path), "not a directory"))
            return report

        pattern = "**/*" if self.recursive else "*"
        for file_path in sorted(directory_path.glob(pattern)):
            if not file_path.is_file() or file_path.name.startswith("."):
                continue
            extension = file_path.suffix.lower()
            if extension not in EXTENSION_TYPES:
                report.skipped.append(str(file_path))
                continue
            self._safe_load(file_path, category, report)

        return report

    def load_paths(
        self,
        paths: Iterable[Path | str],
        category: str | None = None,
    ) -> LoadReport:
        """Load files and folders from a mixed list of paths.

        This is the method the CLI and the ingestion pipeline use. It never
        raises for a single bad path; every problem is recorded in the report.
        """
        report = LoadReport()
        for raw_path in paths:
            path = Path(raw_path)
            if path.is_dir():
                report.merge(self.load_directory(path, category))
            elif path.exists():
                extension = path.suffix.lower()
                if extension not in EXTENSION_TYPES:
                    report.skipped.append(str(path))
                    continue
                self._safe_load(path, category, report)
            else:
                report.errors.append(LoadError(str(path), "path not found"))
        return report

    # -- internals ---------------------------------------------------------

    def _safe_load(
        self,
        file_path: Path,
        category: str | None,
        report: LoadReport,
    ) -> None:
        try:
            documents = self.load_file(file_path, category)
        except (PipelineError, OSError, ValueError) as exc:
            report.errors.append(LoadError(str(file_path), str(exc)))
            return
        except Exception as exc:  # pragma: no cover - defensive
            report.errors.append(
                LoadError(str(file_path), f"unexpected error: {exc}")
            )
            return

        if not documents:
            report.skipped.append(f"{file_path} (empty)")
            return
        report.documents.extend(documents)

    def _base_metadata(
        self,
        file_path: Path,
        file_type: str,
        category: str | None,
    ) -> dict[str, object]:
        try:
            relative = file_path.resolve().relative_to(self.base_dir)
            source_path = relative.as_posix()
        except ValueError:
            source_path = file_path.resolve().as_posix()

        return {
            "source": file_path.name,
            "source_path": source_path,
            "file_type": file_type,
            "category": category or infer_category(file_path),
        }

    def _load_text(
        self,
        file_path: Path,
        file_type: str,
        metadata: dict[str, object],
    ) -> list[Document]:
        raw = file_path.read_text(encoding="utf-8", errors="replace")
        if not raw.strip():
            return []

        doc_metadata = dict(metadata)
        if file_type == "markdown":
            title = _first_heading(raw)
            if title:
                doc_metadata["title"] = title

        return [Document(page_content=raw, metadata=doc_metadata)]

    def _load_pdf(
        self,
        file_path: Path,
        metadata: dict[str, object],
    ) -> list[Document]:
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover - dependency check
            raise CorruptedDocumentError(
                "pypdf is not installed. Run `pip install -r requirements.txt`."
            ) from exc

        try:
            reader = PdfReader(str(file_path))
            if reader.is_encrypted:
                raise CorruptedDocumentError(
                    f"Encrypted PDF is not supported: {file_path.name}"
                )
            pages = list(reader.pages)
        except CorruptedDocumentError:
            raise
        except Exception as exc:
            raise CorruptedDocumentError(
                f"Could not read PDF {file_path.name}: {exc}"
            ) from exc

        documents: list[Document] = []
        for page_number, page in enumerate(pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:
                raise CorruptedDocumentError(
                    f"Could not extract page {page_number} of "
                    f"{file_path.name}: {exc}"
                ) from exc
            if not text.strip():
                continue
            page_metadata = dict(metadata)
            page_metadata["page"] = page_number
            documents.append(Document(page_content=text, metadata=page_metadata))
        return documents


def load_documents(
    paths: Sequence[Path | str],
    *,
    base_dir: Path | str | None = None,
    recursive: bool = True,
    category: str | None = None,
) -> LoadReport:
    """Convenience wrapper that loads paths and returns a :class:`LoadReport`."""
    loader = DocumentLoader(base_dir=base_dir, recursive=recursive)
    return loader.load_paths(paths, category=category)
