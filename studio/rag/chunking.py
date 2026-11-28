"""Paragraph-aware chunking: :func:`chunk_text` (a pure function).

Rules
-----
1. **Paragraphs** are blocks of text separated by one or more blank lines. A paragraph
   is never cut, unless it is longer than ``max_chars`` on its own.
2. **Packing**: consecutive paragraphs are packed into one chunk while the chunk stays
   within ``target_chars``. A paragraph longer than ``target_chars`` (but within
   ``max_chars``) becomes a chunk of its own.
3. **Oversized paragraphs** (longer than ``max_chars``) are split on sentence boundaries
   (``.``, ``!`` or ``?``, optionally followed by closing quotes or brackets, then
   whitespace), and the sentences are packed like paragraphs. A single sentence longer
   than ``max_chars`` is cut at the last whitespace before the limit (or at the limit).
4. **Headings** are Markdown ATX headings (``#`` to ``######`` and a space). A heading
   always starts a new chunk and stays with the text it introduces (several headings in a
   row stay together); a heading with no text after it produces no chunk. Each chunk
   records its **section**: the path of headings above it (``"Chapter IV > 2. Faces"``).
   Plain-text headings (e.g. an all-caps line) are not detected.
5. **Overlap**: a new chunk inside the same section starts with whole trailing
   paragraphs (or sentences) of the previous chunk, as many as fit in ``overlap_chars``
   and keep the new chunk within ``target_chars``; never a fragment, and never across a
   heading. So overlap is best-effort: after a long paragraph there is none.

Every chunk is one contiguous span of the input: ``chunk.text ==
text[chunk.char_start:chunk.char_end]`` (no rewriting), which makes the character offsets
exact citations. A chunk can be longer than ``max_chars`` only by the length of the
headings it starts with. Sizes are in characters, which is model-independent; the
defaults (target 1,000, max 1,600) stay well under the 512-token input limit of the
embedding and rerank models (about 4 characters per token in English prose).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["Chunk", "ChunkingConfig", "chunk_text"]

SECTION_SEPARATOR = " > "

_BLANK_LINES = re.compile(r"\n[ \t\r]*\n(?:[ \t\r]*\n)*")
_HEADING = re.compile(r"(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*")
_SENTENCE_END = re.compile(r"[.!?]+[\"'”’)\]]*(?=\s)")


@dataclass(frozen=True)
class ChunkingConfig:
    """Sizes in characters (see the module docstring for how each is used)."""

    target_chars: int = 1000
    max_chars: int = 1600
    overlap_chars: int = 200

    def __post_init__(self) -> None:
        if not 0 <= self.overlap_chars < self.target_chars <= self.max_chars:
            raise ValueError("need 0 <= overlap_chars < target_chars <= max_chars")


@dataclass(frozen=True)
class Chunk:
    """One chunk: a contiguous span of the document."""

    ordinal: int
    """Position of the chunk in the document (0, 1, ...)."""
    text: str
    char_start: int
    char_end: int
    para_start: int
    """Index of the first paragraph the chunk touches (0-based; headings count)."""
    para_end: int
    """Index of the last paragraph the chunk touches (inclusive)."""
    section: str
    """Heading path above the chunk, ``""`` before the first heading."""


@dataclass(frozen=True)
class _Unit:
    """A packing unit: a heading, a paragraph, or one sentence of an oversized paragraph."""

    start: int
    end: int
    para: int
    section: str
    heading: bool


def chunk_text(text: str, config: ChunkingConfig | None = None) -> list[Chunk]:
    """Split ``text`` into chunks (rules in the module docstring)."""
    config = config or ChunkingConfig()
    chunks: list[Chunk] = []
    current: list[_Unit] = []

    def emit() -> None:
        if any(not u.heading for u in current):
            body = next(u for u in current if not u.heading)
            chunks.append(
                Chunk(
                    ordinal=len(chunks),
                    text=text[current[0].start : current[-1].end],
                    char_start=current[0].start,
                    char_end=current[-1].end,
                    para_start=current[0].para,
                    para_end=current[-1].para,
                    section=body.section,
                )
            )

    for unit in _units(text, config):
        has_body = any(not u.heading for u in current)
        if unit.heading:
            if has_body:
                emit()
                current = []
            current.append(unit)
        elif has_body and unit.end - current[0].start > config.target_chars:
            emit()
            current = [*_overlap(current, unit, config), unit]
        else:
            current.append(unit)
    emit()
    return chunks


def _overlap(previous: list[_Unit], unit: _Unit, config: ChunkingConfig) -> list[_Unit]:
    """Whole trailing body units of ``previous`` to repeat before ``unit``."""
    tail: list[_Unit] = []
    for candidate in reversed(previous):
        if candidate.heading:
            break
        if previous[-1].end - candidate.start > config.overlap_chars:
            break
        if unit.end - candidate.start > config.target_chars:
            break
        tail.insert(0, candidate)
    if len(tail) == sum(not u.heading for u in previous):
        return []  # would repeat the whole previous chunk
    return tail


def _units(text: str, config: ChunkingConfig) -> list[_Unit]:
    units: list[_Unit] = []
    headings: list[tuple[int, str]] = []  # (level, title) of the enclosing headings
    para = 0
    for start, end in _paragraph_spans(text):
        first_line_end = text.find("\n", start, end)
        first_line_end = end if first_line_end == -1 else first_line_end
        match = _HEADING.fullmatch(text[start:first_line_end].rstrip("\r"))
        if match:
            level, title = len(match.group(1)), match.group(2).strip()
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, title))
            heading_end = start + len(text[start:first_line_end].rstrip())
            units.append(_Unit(start, heading_end, para, _section(headings), heading=True))
            para += 1
            # Text on the lines right under the heading (no blank line): its own paragraph.
            start = _skip_space(text, first_line_end, end)
            if start >= end:
                continue
        section = _section(headings)
        if end - start <= config.max_chars:
            units.append(_Unit(start, end, para, section, heading=False))
        else:
            units.extend(
                _Unit(s, e, para, section, heading=False)
                for s, e in _sentence_spans(text, start, end, config.max_chars)
            )
        para += 1
    return units


def _section(headings: list[tuple[int, str]]) -> str:
    return SECTION_SEPARATOR.join(title for _, title in headings)


def _paragraph_spans(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` of each paragraph, leading and trailing whitespace excluded."""
    spans: list[tuple[int, int]] = []
    position = 0
    for separator in [*_BLANK_LINES.finditer(text), None]:
        stop = separator.start() if separator else len(text)
        start = _skip_space(text, position, stop)
        end = stop
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            spans.append((start, end))
        position = separator.end() if separator else len(text)
    return spans


def _sentence_spans(text: str, start: int, end: int, max_chars: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    position = start
    for match in _SENTENCE_END.finditer(text, start, end):
        spans.extend(_hard_split(text, position, match.end(), max_chars))
        position = _skip_space(text, match.end(), end)
    if position < end:
        spans.extend(_hard_split(text, position, end, max_chars))
    return spans


def _hard_split(text: str, start: int, end: int, max_chars: int) -> list[tuple[int, int]]:
    """Cut a span longer than ``max_chars`` at whitespace (or at the limit)."""
    spans: list[tuple[int, int]] = []
    while end - start > max_chars:
        cut = text.rfind(" ", start + 1, start + max_chars + 1)
        cut = cut if cut > start else start + max_chars
        piece_end = cut
        while piece_end > start and text[piece_end - 1].isspace():
            piece_end -= 1
        spans.append((start, piece_end))
        start = _skip_space(text, cut, end)
    if start < end:
        spans.append((start, end))
    return spans


def _skip_space(text: str, position: int, stop: int) -> int:
    while position < stop and text[position].isspace():
        position += 1
    return position
