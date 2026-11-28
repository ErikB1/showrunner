"""The simulated user: answers the asked field from the case and classifies each question."""

from __future__ import annotations

from typing import Any

from evals.datasets import ASKABLE_FIELDS, BriefCase
from evals.interview import SimulatedUser
from studio.schemas import FieldProblem
from studio.stages.interview import InterviewQuestion

TRUTH: dict[str, Any] = {
    "audience": "kids",
    "tone": "playful",
    "style_references": ["Studio Ghibli"],
    "duration_s": 30,
    "aspect_ratio": "1:1",
    "characters": [],
    "must_have": [],
    "must_avoid": [],
}


def make_case() -> BriefCase:
    answers: dict[str, Any] = {f: f"{f} answer" for f in ASKABLE_FIELDS if f != "tone"}
    answers["duration_s"] = [{"text": "ten minutes", "invalid": True}, "30 seconds"]
    answers["audience"] = {"text": "kids, square please", "also": ["aspect_ratio"]}
    return BriefCase.model_validate(
        {
            "id": "c1",
            "note": "n",
            "request": "A playful video.",
            "stated": ["tone"],
            "truth": TRUTH,
            "answers": answers,
        }
    )


def question(field: Any, number: int) -> InterviewQuestion:
    return InterviewQuestion(
        field=field,
        question=f"What about {field}?",
        number=number,
        max_questions=10,
        missing=[FieldProblem(field=field, kind="missing", message="not given")],
    )


def test_answers_the_asked_field_in_order_and_repeats_the_last_answer() -> None:
    user = SimulatedUser(make_case())
    assert user.answer(question("duration_s", 1)) == "ten minutes"
    assert user.answer(question("duration_s", 2)) == "30 seconds"
    assert user.answer(question("duration_s", 3)) == "30 seconds"
    assert user.answer(question("must_have", 4)) == "must_have answer"
    assert [t.number for t in user.turns] == [1, 2, 3, 4]
    assert user.turns[0].question == "What about duration_s?"


def test_a_re_ask_after_an_invalid_answer_is_expected_otherwise_unnecessary() -> None:
    user = SimulatedUser(make_case())
    user.answer(question("duration_s", 1))  # invalid
    user.answer(question("duration_s", 2))  # expected re-ask
    user.answer(question("duration_s", 3))  # the valid answer was not taken up
    first, second, third = user.turns
    assert (first.reask, first.after_invalid, first.unnecessary) == (False, False, False)
    assert (second.reask, second.after_invalid, second.unnecessary) == (True, True, False)
    assert (third.reask, third.after_invalid, third.unnecessary) == (True, False, True)


def test_stated_fields_and_fields_given_in_passing_are_unnecessary_to_ask() -> None:
    user = SimulatedUser(make_case())
    assert user.answer(question("tone", 1)) == "playful"  # stated: restates the truth
    user.answer(question("audience", 2))  # also gives the aspect ratio
    user.answer(question("aspect_ratio", 3))
    tone, audience, ratio = user.turns
    assert tone.unnecessary
    assert not tone.reask
    assert not audience.unnecessary
    assert ratio.unnecessary
    assert not ratio.reask


def test_users_do_not_share_state() -> None:
    case = make_case()
    a, b = SimulatedUser(case), SimulatedUser(case)
    a.answer(question("duration_s", 1))
    assert b.answer(question("duration_s", 1)) == "ten minutes"
    assert len(b.turns) == 1
