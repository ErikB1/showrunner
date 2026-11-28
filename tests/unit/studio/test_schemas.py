"""The creative brief and the deterministic completeness check (``brief_problems``)."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from studio.schemas import (
    FIELD_ORDER,
    BriefDraft,
    CharacterDraft,
    CreativeBrief,
    brief_problems,
)

COMPLETE: dict[str, Any] = {
    "request": "A noir short about a cat detective in a rainy city.",
    "audience": "adult animation fans",
    "tone": "moody, wry",
    "style_references": ["Sin City", "1940s film noir"],
    "duration_s": 45,
    "aspect_ratio": "16:9",
    "characters": [{"name": "Whiskers", "description": "grey tabby in a trench coat"}],
    "must_have": ["rain on neon signs"],
    "must_avoid": ["gore"],
}


def draft(**changes: Any) -> BriefDraft:
    return BriefDraft.model_validate({**COMPLETE, **changes})


def fields(d: BriefDraft) -> list[str]:
    return [p.field for p in brief_problems(d)]


def test_a_complete_draft_has_no_problems_and_validates() -> None:
    d = draft()
    assert brief_problems(d) == []
    brief = d.to_brief()
    assert isinstance(brief, CreativeBrief)
    assert brief.characters[0].name == "Whiskers"


def test_an_empty_draft_misses_every_field_in_order() -> None:
    problems = brief_problems(BriefDraft())
    assert [p.field for p in problems] == list(FIELD_ORDER)
    assert all(p.kind == "missing" for p in problems)
    assert problems[4].message == "duration (seconds): not given"


@pytest.mark.parametrize(
    ("changes", "field", "message"),
    [
        ({"duration_s": 61}, "duration_s", "duration (seconds): must be at most 60 (got 61)"),
        ({"duration_s": 180}, "duration_s", "duration (seconds): must be at most 60 (got 180)"),
        ({"duration_s": 2}, "duration_s", "duration (seconds): must be at least 5 (got 2)"),
        (
            {"aspect_ratio": "4:3"},
            "aspect_ratio",
            "aspect ratio: must be one of '16:9', '9:16' or '1:1' (got '4:3')",
        ),
        ({"audience": "   "}, "audience", "audience: must not be empty"),
        ({"tone": "x" * 201}, "tone", "tone: must be at most 200 characters"),
        ({"style_references": []}, "style_references", "style references: must list at least 1"),
        ({"must_have": ["ok", " "]}, "must_have", "must-haves[1]: must not be empty"),
        (
            {"characters": [{"name": "Whiskers", "description": ""}]},
            "characters",
            "characters[0].description: must not be empty",
        ),
    ],
)
def test_invalid_values_are_reported_with_a_reason(
    changes: dict[str, Any], field: str, message: str
) -> None:
    problems = brief_problems(draft(**changes))
    assert len(problems) == 1
    assert problems[0].field == field
    assert problems[0].kind == "invalid"
    assert problems[0].message.startswith(message)


def test_explicit_none_lists_are_valid_but_unset_lists_are_missing() -> None:
    assert brief_problems(draft(characters=[], must_have=[], must_avoid=[])) == []
    assert fields(draft(characters=None, must_avoid=None)) == ["characters", "must_avoid"]


def test_one_problem_per_field_mixed_missing_and_invalid_in_field_order() -> None:
    d = BriefDraft(
        request="a fox",
        duration_s=900,
        aspect_ratio="cinemascope",
        characters=[CharacterDraft(name=""), CharacterDraft(name="Fox")],
    )
    problems = brief_problems(d)
    assert [(p.field, p.kind) for p in problems] == [
        ("audience", "missing"),
        ("tone", "missing"),
        ("style_references", "missing"),
        ("duration_s", "invalid"),
        ("aspect_ratio", "invalid"),
        ("characters", "invalid"),
        ("must_have", "missing"),
        ("must_avoid", "missing"),
    ]
    assert str(problems[3]) == problems[3].message


def test_to_brief_raises_on_an_incomplete_draft_and_strips_text() -> None:
    with pytest.raises(ValidationError):
        draft(tone=None).to_brief()
    assert draft(audience="  teens  ").to_brief().audience == "teens"


def test_the_brief_is_strict() -> None:
    with pytest.raises(ValidationError):
        CreativeBrief.model_validate({**COMPLETE, "budget": 10})
    with pytest.raises(ValidationError):
        CreativeBrief.model_validate({**COMPLETE, "duration_s": 30.5})
