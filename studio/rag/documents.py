"""Documents to ingest: the bundled corpus and the user's reference files.

The bundled corpus lives in ``studio/rag/corpus/``: Markdown files plus ``manifest.yaml``,
which records for each file its source id, title, author, year, URL and the basis for
its public-domain status (or that it is an original note). :func:`load_corpus` reads it.

User reference material is plain text or Markdown (:func:`load_reference_file`). Its
source ids are prefixed ``user:`` so they can never collide with a corpus id, and its
documents are marked ``user_supplied`` (searchable on its own with
``SearchFilter(user_supplied=True)``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

__all__ = ["CORPUS_DIR", "Document", "load_corpus", "load_reference_file"]

CORPUS_DIR = Path(__file__).with_name("corpus")
REFERENCE_SUFFIXES = (".txt", ".md", ".markdown")
USER_PREFIX = "user:"
_HEADING_LINE = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+(\S.*?)(?:[ \t]+#+)?[ \t]*$", re.MULTILINE)


@dataclass(frozen=True)
class Document:
    source_id: str
    title: str
    text: str
    author: str | None = None
    year: int | None = None
    url: str | None = None
    user_supplied: bool = False


def load_corpus(directory: Path = CORPUS_DIR) -> list[Document]:
    """The documents listed in ``directory/manifest.yaml``, in manifest order."""
    manifest = yaml.safe_load((directory / "manifest.yaml").read_text(encoding="utf-8"))
    return [
        Document(
            source_id=entry["source_id"],
            title=entry["title"],
            text=(directory / entry["file"]).read_text(encoding="utf-8"),
            author=entry.get("author"),
            year=entry.get("year"),
            url=entry.get("url"),
        )
        for entry in manifest["documents"]
    ]


def load_reference_file(
    path: Path, *, source_id: str | None = None, title: str | None = None
) -> Document:
    """A user's reference file (``.txt`` / ``.md`` / ``.markdown``, UTF-8 with or without a
    byte-order mark; newlines are normalised to ``\n`` on reading).

    ``source_id`` defaults to the file name and is prefixed ``user:``; ``title`` defaults
    to the file's first Markdown heading, else the file name without its suffix.
    """
    if path.suffix.lower() not in REFERENCE_SUFFIXES:
        raise ValueError(f"reference files must be {'/'.join(REFERENCE_SUFFIXES)}: {path}")
    text = path.read_text(encoding="utf-8-sig")  # drops a byte-order mark, if any
    return Document(
        source_id=USER_PREFIX + (source_id or path.name),
        title=title or _first_heading(text) or path.stem,
        text=text,
        user_supplied=True,
    )


def _first_heading(text: str) -> str | None:
    match = _HEADING_LINE.search(text)
    return match.group(1) if match else None
