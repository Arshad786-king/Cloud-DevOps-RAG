"""Shared pytest fixtures and helpers.

The PDF fixture is built by hand so the tests need no extra PDF library.
Every test runs offline: no Gemini API key is required.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make the project root importable when pytest is started from anywhere.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.embeddings import Embeddings  # noqa: E402


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def build_pdf(path: Path, pages: list[list[str]]) -> Path:
    """Write a minimal but valid multi-page PDF with extractable text."""
    path.parent.mkdir(parents=True, exist_ok=True)

    objects: dict[int, bytes] = {}
    page_ids: list[int] = []
    font_id = 3 + 2 * len(pages)

    next_id = 3
    for lines in pages:
        page_id, content_id = next_id, next_id + 1
        next_id += 2
        page_ids.append(page_id)

        commands = ["BT", "/F1 12 Tf", "72 720 Td"]
        for line in lines:
            commands.append(f"({_escape_pdf_text(line)}) Tj")
            commands.append("0 -18 Td")
        commands.append("ET")
        stream = "\n".join(commands).encode("latin-1")

        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>"
        ).encode("latin-1")
        objects[content_id] = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream"
        )

    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[2] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>"
    ).encode("latin-1")
    objects[font_id] = (
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    )

    output = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for object_id in sorted(objects):
        offsets[object_id] = len(output)
        output += f"{object_id} 0 obj\n".encode("latin-1")
        output += objects[object_id]
        output += b"\nendobj\n"

    xref_offset = len(output)
    size = max(objects) + 1
    output += f"xref\n0 {size}\n".encode("latin-1")
    output += b"0000000000 65535 f \n"
    for object_id in range(1, size):
        if object_id in offsets:
            output += f"{offsets[object_id]:010d} 00000 n \n".encode("latin-1")
        else:
            output += b"0000000000 65535 f \n"
    output += (
        f"trailer\n<< /Size {size} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("latin-1")

    path.write_bytes(bytes(output))
    return path


class FakeEmbeddings(Embeddings):
    """Deterministic 2D embeddings: one axis per topic.

    Docker sentences get a high first value, Git sentences get a high second
    value. This creates a clear topic boundary without any network call.
    """

    DOCKER_WORDS = ("docker", "container", "image", "volume")
    GIT_WORDS = ("git", "branch", "commit", "merge")

    @classmethod
    def _embed(cls, text: str) -> list[float]:
        lowered = text.lower()
        docker = sum(lowered.count(word) for word in cls.DOCKER_WORDS)
        git = sum(lowered.count(word) for word in cls.GIT_WORDS)
        if docker == 0 and git == 0:
            return [0.1, 0.1]
        return [float(docker), float(git)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


@pytest.fixture
def sample_tree(tmp_path: Path) -> Path:
    """Create a small data folder with Markdown, TXT, a PDF and extra files."""
    data_dir = tmp_path / "data"

    cloud_dir = data_dir / "cloud"
    cloud_dir.mkdir(parents=True)
    (cloud_dir / "cloud_basics.md").write_text(
        "# Cloud Basics\n\n"
        "Cloud computing rents servers over the internet.\n\n"
        "## Service models\n\n"
        "IaaS gives virtual machines.\n"
        "PaaS runs your code.\n"
        "SaaS is ready to use.\n",
        encoding="utf-8",
    )

    devops_dir = data_dir / "devops"
    devops_dir.mkdir(parents=True)
    (devops_dir / "git.md").write_text(
        "# Git Guide\n\n"
        "## Commits\n\n"
        "A commit records changes.\n\n"
        "## Branches\n\n"
        "A branch isolates work.\n",
        encoding="utf-8",
    )
    (devops_dir / "notes.txt").write_text(
        "Linux note: use ls -la to list all files.\n"
        "Then read a file with cat or less.\n",
        encoding="utf-8",
    )

    pdf_dir = data_dir / "pdf"
    build_pdf(
        pdf_dir / "cloud_paper.pdf",
        [
            ["Cloud computing basics", "Regions contain availability zones"],
            ["Amazon S3 stores objects in buckets"],
        ],
    )

    # Unsupported file type: must be skipped, not loaded.
    scripts_dir = data_dir / "scripts"
    scripts_dir.mkdir(parents=True)
    (scripts_dir / "demo.sh").write_text("echo hello\n", encoding="utf-8")

    return data_dir


@pytest.fixture
def empty_file(tmp_path: Path) -> Path:
    path = tmp_path / "empty.md"
    path.write_text("   \n\n\t\n", encoding="utf-8")
    return path


@pytest.fixture
def corrupted_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"%PDF-1.4\nthis is not a real pdf")
    return path


@pytest.fixture
def fake_embeddings() -> FakeEmbeddings:
    return FakeEmbeddings()


@pytest.fixture
def semantic_text() -> str:
    """Two clear topics, long enough to need splitting at a 150-char cap."""
    return (
        "Docker builds images from a Dockerfile. A container runs an image. "
        "Docker images use layers and a cache. Containers share the host kernel. "
        "A Docker volume keeps data after the container stops. "
        "Every Docker image starts from a base image. "
        "Git records commits in a repository. A branch holds a line of commits. "
        "A Git merge combines two branches. Each commit stores a change. "
        "Git remotes copy commits to a server. Branches keep work separate."
    )
