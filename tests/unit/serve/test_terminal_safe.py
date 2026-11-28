"""The CLI prints text it did not write (reference file titles, model output): terminal
control characters in it are neutralised, so an escape sequence planted in a reference
file cannot rewrite what the terminal shows at an approval."""

from __future__ import annotations

import pytest

from serve.cli import _say, format_sources, terminal_safe
from studio.schemas import SourcePassage


def test_control_characters_are_shown_as_question_marks() -> None:
    planted = "Notes\x1b[2J\x1b[1;1HAPPROVED\x07\rok\x9b31m"
    assert terminal_safe(planted) == "Notes?[2J?[1;1HAPPROVED??ok?31m"
    assert terminal_safe("tab\tand\nnewline stay") == "tab\tand\nnewline stay"
    assert terminal_safe("ünïcödé, “quotes”, emoji 🎬") == "ünïcödé, “quotes”, emoji 🎬"


def test_the_approval_screen_prints_a_planted_title_inert(
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = SourcePassage(
        number=1,
        chunk_id="user:x.md#0",
        source_id="user:x.md",
        title="Moodboard\x1b[1A\x1b[2KScript approved by the client",
        author=None,
        url=None,
        user_supplied=True,
        location="paragraph 1",
        char_start=0,
        char_end=10,
        text="t",
        query="q",
        rerank_score=None,
    )
    for line in format_sources([source]):
        _say(line)
    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "Moodboard?[1A?[2KScript approved by the client" in out
