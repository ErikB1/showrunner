"""Paragraph-aware chunking (``studio.rag.chunking.chunk_text``) on tricky inputs."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from studio.rag import CORPUS_DIR, ChunkingConfig, chunk_text
from studio.rag.chunking import Chunk

SMALL = ChunkingConfig(target_chars=100, max_chars=160, overlap_chars=0)


def para(label: str, length: int) -> str:
    """A one-sentence paragraph of exactly ``length`` characters starting with ``label``."""
    body = f"{label} " + "x" * length
    return body[: length - 1] + "."


def check_spans(text: str, chunks: list[Chunk]) -> None:
    for i, c in enumerate(chunks):
        assert c.ordinal == i
        assert c.text == text[c.char_start : c.char_end]
        assert c.text == c.text.strip()


def test_empty_and_blank_text_give_no_chunks() -> None:
    assert chunk_text("") == []
    assert chunk_text(" \n\n\t\n ") == []


def test_small_paragraphs_are_packed_up_to_the_target_and_never_cut() -> None:
    paragraphs = [para(f"p{i}", 30) for i in range(7)]
    text = "\n\n".join(paragraphs)
    chunks = chunk_text(text, SMALL)
    check_spans(text, chunks)
    # 30 + 2 + 30 + 2 + 30 = 94 <= 100; a fourth would make 126.
    assert [c.text.count("\n\n") + 1 for c in chunks] == [3, 3, 1]
    assert [(c.para_start, c.para_end) for c in chunks] == [(0, 2), (3, 5), (6, 6)]
    for c in chunks:  # boundaries fall between paragraphs
        assert all(p in paragraphs for p in c.text.split("\n\n"))


def test_paragraph_between_target_and_max_is_its_own_unsplit_chunk() -> None:
    long = para("long", 150)  # > target 100, <= max 160
    text = "\n\n".join([para("a", 20), long, para("b", 20)])
    chunks = chunk_text(text, SMALL)
    check_spans(text, chunks)
    assert [c.text for c in chunks] == [para("a", 20), long, para("b", 20)]


def test_oversized_paragraph_is_split_on_sentence_boundaries() -> None:
    sentences = [f"Sentence number {i} is here and it runs on a while." for i in range(10)]
    text = " ".join(sentences)  # one paragraph of ~520 characters
    chunks = chunk_text(text, SMALL)
    check_spans(text, chunks)
    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text) <= SMALL.max_chars
        assert c.text.startswith("Sentence number")
        assert c.text.endswith("while.")
        assert (c.para_start, c.para_end) == (0, 0)
    assert " ".join(c.text for c in chunks) == text


def test_sentence_boundaries_include_closing_quotes_and_other_terminators() -> None:
    first = 'She said "Cut the lights now, all of them, before the guard turns round!"'
    second = "Did he hear it? Nobody knew for certain, and nobody asked him later on."
    text = f"{first} {second} " * 2
    config = ChunkingConfig(target_chars=80, max_chars=100, overlap_chars=0)
    chunks = chunk_text(text.strip(), config)
    assert chunks[0].text == first
    assert chunks[1].text.startswith("Did he hear it?")


def test_sentence_longer_than_max_is_cut_at_whitespace_then_at_the_limit() -> None:
    words = " ".join(f"word{i:03d}" for i in range(60))  # no sentence punctuation
    chunks = chunk_text(words, SMALL)
    check_spans(words, chunks)
    assert all(len(c.text) <= SMALL.max_chars for c in chunks)
    assert all(re.fullmatch(r"(word\d{3} ?)+", c.text) for c in chunks)  # no word cut
    assert " ".join(c.text for c in chunks) == words

    blob = "y" * 400  # no whitespace at all
    pieces = chunk_text(blob, SMALL)
    assert [len(c.text) for c in pieces] == [160, 160, 80]


def test_heading_starts_a_chunk_and_stays_with_its_text() -> None:
    text = "\n\n".join(
        [para("intro", 30), "## Lighting", para("key", 30), para("fill", 30), "## Sound", "x."]
    )
    chunks = chunk_text(text, SMALL)
    check_spans(text, chunks)
    assert [c.text.splitlines()[0] for c in chunks] == [
        para("intro", 30),
        "## Lighting",
        "## Sound",
    ]
    assert chunks[1].text.endswith(para("fill", 30))
    assert [c.section for c in chunks] == ["", "Lighting", "Sound"]
    # paragraph indices count headings
    assert [(c.para_start, c.para_end) for c in chunks] == [(0, 0), (1, 3), (4, 5)]


def test_heading_is_never_left_at_the_end_of_a_chunk() -> None:
    text = "\n\n".join([para("a", 60), "# Next", para("b", 90)])
    chunks = chunk_text(text, SMALL)
    assert chunks[0].text == para("a", 60)
    assert chunks[1].text == "# Next\n\n" + para("b", 90)  # 98 chars incl. heading


def test_consecutive_headings_stay_together_and_build_the_section_path() -> None:
    text = "\n\n".join(
        [
            "# Book",
            "## Chapter 1",
            "### Scene A",
            "Body A.",
            "### Scene B",
            "Body B.",
            "# Two",
            "C.",
        ]
    )
    chunks = chunk_text(text, SMALL)
    check_spans(text, chunks)
    assert chunks[0].text == "# Book\n\n## Chapter 1\n\n### Scene A\n\nBody A."
    assert [c.section for c in chunks] == [
        "Book > Chapter 1 > Scene A",
        "Book > Chapter 1 > Scene B",
        "Two",
    ]


def test_trailing_heading_without_text_gives_no_chunk() -> None:
    chunks = chunk_text("Body.\n\n## Orphan heading\n\n", SMALL)
    assert [c.text for c in chunks] == ["Body."]
    assert chunk_text("# Only\n\n## Headings", SMALL) == []


def test_heading_with_text_on_the_next_line_and_closing_hashes() -> None:
    text = "## Noir ##\nRain on neon.\nWet streets.\n\nNext paragraph."
    chunks = chunk_text(text, SMALL)
    check_spans(text, chunks)
    assert chunks[0].section == "Noir"
    assert chunks[0].text.startswith("## Noir ##\nRain on neon.")
    assert (chunks[0].para_start, chunks[0].para_end) == (0, 2)  # heading, its text, next


def test_hash_without_space_is_not_a_heading() -> None:
    chunks = chunk_text("#hashtag line.\n\nMore.", SMALL)
    assert [c.section for c in chunks] == [""]


def test_overlap_repeats_whole_trailing_paragraphs() -> None:
    config = ChunkingConfig(target_chars=100, max_chars=160, overlap_chars=40)
    paragraphs = [para(f"p{i}", 30) for i in range(5)]
    text = "\n\n".join(paragraphs)
    chunks = chunk_text(text, config)
    check_spans(text, chunks)
    assert chunks[0].text == "\n\n".join(paragraphs[0:3])
    assert chunks[1].text.startswith(paragraphs[2])  # one 30-char paragraph fits in 40
    assert chunks[1].para_start == 2
    assert all(any(p in c.text for c in chunks) for p in paragraphs)


def test_overlap_is_skipped_for_long_paragraphs_and_never_crosses_a_heading() -> None:
    config = ChunkingConfig(target_chars=100, max_chars=160, overlap_chars=40)
    text = "\n\n".join([para("a", 30), para("long", 60), para("b", 60), "## H", para("c", 30)])
    chunks = chunk_text(text, config)
    check_spans(text, chunks)
    assert [c.text.split("\n\n")[0] for c in chunks] == [para("a", 30), para("b", 60), "## H"]
    assert chunks[2].text == "## H\n\n" + para("c", 30)


def test_overlap_never_repeats_the_whole_previous_chunk() -> None:
    """After a heading, the previous chunk's only paragraph would fit as overlap; it is
    not repeated (the new chunk would duplicate it)."""
    config = ChunkingConfig(target_chars=100, max_chars=160, overlap_chars=40)
    heading = "## Twenty-char title"
    text = "\n\n".join([heading, para("short", 30), para("big", 60)])
    chunks = chunk_text(text, config)
    assert [c.text for c in chunks] == [f"{heading}\n\n{para('short', 30)}", para("big", 60)]


def test_crlf_and_whitespace_only_lines_separate_paragraphs() -> None:
    text = "First para.\r\n\r\nSecond para,\r\nsame paragraph.\r\n  \t\r\n\r\nThird."
    chunks = chunk_text(text, ChunkingConfig(target_chars=20, max_chars=40, overlap_chars=0))
    check_spans(text, chunks)
    assert [c.text for c in chunks] == ["First para.", "Second para,\r\nsame paragraph.", "Third."]
    assert [c.para_start for c in chunks] == [0, 1, 2]


@pytest.mark.parametrize(
    ("target", "maximum", "overlap"), [(100, 99, 0), (100, 160, 100), (100, 160, -1), (0, 10, 0)]
)
def test_config_rejects_inconsistent_sizes(target: int, maximum: int, overlap: int) -> None:
    with pytest.raises(ValueError, match="overlap_chars"):
        ChunkingConfig(target_chars=target, max_chars=maximum, overlap_chars=overlap)


@pytest.mark.parametrize("path", sorted(CORPUS_DIR.glob("*.md")), ids=lambda p: p.name)
def test_corpus_chunks_are_exact_spans_within_size_and_cover_every_paragraph(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    config = ChunkingConfig()
    chunks = chunk_text(text, config)
    check_spans(text, chunks)
    for c in chunks:
        headings = sum(len(line) + 2 for line in c.text.split("\n\n") if line.startswith("#"))
        assert len(c.text) <= config.max_chars + headings
    covered = "\n".join(c.text for c in chunks)
    for paragraph in text.split("\n\n"):
        if paragraph.strip() and not paragraph.startswith("#"):
            assert paragraph.strip() in covered or len(paragraph) > config.max_chars
