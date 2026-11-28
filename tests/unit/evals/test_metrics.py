"""The metric functions: field matching rules and the retrieval metrics."""

from __future__ import annotations

import pytest

from evals.metrics import (
    citation_stats,
    content_words,
    criterion_stats,
    field_matches,
    list_matches,
    mean,
    recall_at_k,
    reciprocal_rank,
    text_matches,
)
from studio.schemas import CharacterDraft

# --------------------------------------------------------------------------- text


def test_content_words_lowercase_drop_stop_words_letters_and_plurals() -> None:
    assert content_words("The Kids, aged 6-9!") == {"kid", "aged", "6", "9"}
    assert content_words("the couple's friends") == {"couple", "friend"}  # "s" dropped
    assert content_words("glass bus") == {"glass", "bus"}  # -ss and short words kept
    assert content_words("a of the") == set()


@pytest.mark.parametrize(
    ("truth", "value", "ok"),
    [
        ("kids aged 6-9", "children aged 6 to 9", True),  # 3 of 4 words
        ("kids aged 6 to 9", "kids aged six to nine", True),  # 2 of 4: half is enough
        ("kids aged 6 to 9", "children", False),
        ("playful", "Playful and warm", True),
        ("moody and slow", "slow-paced", True),
        ("tense and cynical", "noir", False),
        ("playful", None, False),
        ("playful", "   ", False),
        ("the", "anything", True),  # no content words: any non-empty value
    ],
)
def test_text_rule_needs_half_of_the_truth_words(truth: str, value: str | None, ok: bool) -> None:
    assert text_matches(truth, value) is ok


# --------------------------------------------------------------------------- lists


def test_list_rule_ignores_how_items_are_split() -> None:
    truth = ["Wes Anderson", "pastel colours", "symmetrical shots"]
    assert list_matches(truth, ["Wes Anderson-ish", "pastel", "symmetrical"])
    assert list_matches(truth, ["Wes Anderson style with pastel colours and symmetrical shots"])


def test_list_rule_needs_every_truth_item() -> None:
    assert not list_matches(["fresh croissants", "blue front door"], ["croissants"])


def test_list_rule_rejects_invented_items() -> None:
    assert not list_matches(["scary scenes"], ["scary scenes", "a fox"])


def test_empty_truth_list_matches_only_an_empty_list() -> None:
    assert list_matches([], [])
    assert not list_matches([], ["saving money"])
    assert not list_matches([], None)
    assert not list_matches(["rain"], [])
    assert not list_matches(["rain"], None)


# --------------------------------------------------------------------------- fields


def test_numbers_and_enums_need_exact_equality() -> None:
    assert field_matches("duration_s", 30, 30)
    assert not field_matches("duration_s", 30, 600)
    assert not field_matches("duration_s", 30, None)
    assert field_matches("aspect_ratio", "9:16", "9:16")
    assert not field_matches("aspect_ratio", "9:16", "vertical")


def test_text_fields_use_the_text_rule() -> None:
    assert field_matches("audience", "teens", "Teens on TikTok")
    assert not field_matches("tone", "wistful", None)


def test_characters_match_by_count_and_name() -> None:
    truth = [
        {"name": "Boo", "description": "a little ghost"},
        {"name": "Soot", "description": "a black cat"},
    ]
    produced = [
        CharacterDraft(name="Soot", description="cat"),  # order and description are free
        CharacterDraft(name="Boo the ghost"),
    ]
    assert field_matches("characters", truth, produced)
    assert field_matches("characters", truth, [c.model_dump() for c in produced])  # dicts too
    assert not field_matches("characters", truth, produced[:1])  # count differs
    assert not field_matches("characters", truth, [produced[0], produced[0]])  # Boo missing
    assert field_matches("characters", [], [])
    assert not field_matches("characters", [], [CharacterDraft(name="volunteers")])
    assert not field_matches("characters", truth, None)


def test_list_fields_use_the_list_rule() -> None:
    assert field_matches("must_avoid", ["scary scenes"], ["nothing scary"])
    assert field_matches("must_have", [], [])
    assert not field_matches("style_references", ["Studio Ghibli"], None)


def test_an_unknown_field_has_no_rule() -> None:
    with pytest.raises(ValueError, match="no matching rule"):
        field_matches("request", "x", "x")


# --------------------------------------------------------------------------- retrieval


def test_recall_at_k_is_the_share_of_spans_found_in_the_top_k() -> None:
    ranked = [set(), {1}, {0, 1}, set()]
    assert recall_at_k(ranked, 2, 1) == 0.0
    assert recall_at_k(ranked, 2, 2) == 0.5
    assert recall_at_k(ranked, 2, 3) == 1.0
    assert recall_at_k(ranked, 2, 10) == 1.0  # k beyond the list
    with pytest.raises(ValueError, match="at least one"):
        recall_at_k(ranked, 0, 1)


def test_reciprocal_rank_of_the_first_hit() -> None:
    assert reciprocal_rank([{0}, set()]) == 1.0
    assert reciprocal_rank([set(), set(), {1}]) == pytest.approx(1 / 3)
    assert reciprocal_rank([set(), set()]) == 0.0
    assert reciprocal_rank([]) == 0.0


def test_mean_of_nothing_is_zero() -> None:
    assert mean([]) == 0.0
    assert mean([1.0, 0.0, 0.5]) == 0.5


# --------------------------------------------------------------------------- script


def test_citation_stats_validity_and_coverage() -> None:
    stats = citation_stats([[1, 2], [], [2, 9]], [1, 2, 3, 4])
    assert (stats.scenes, stats.scenes_cited) == (3, 2)
    assert (stats.citations, stats.citations_valid) == (4, 3)  # 9 was not retrieved
    assert (stats.retrieved, stats.retrieved_cited) == (4, 2)
    empty = citation_stats([[], []], [])
    assert (empty.scenes_cited, empty.citations, empty.retrieved) == (0, 0, 0)


def test_criterion_stats_counts_only_judged_rounds() -> None:
    rounds = [
        [{"criterion": "citations", "score": 1, "passed": False}],  # code rejected
        [
            {"criterion": "citations", "score": 5, "passed": True},
            {"criterion": "grounded", "score": 2, "passed": False},
            {"criterion": "other", "score": 5, "passed": True},  # not asked for: ignored
        ],
    ]
    stats = criterion_stats(rounds, ["citations", "grounded", "story"])
    assert stats["citations"].__dict__ == {"judged": 2, "passed": 1, "mean_score": 3.0}
    assert stats["grounded"].__dict__ == {"judged": 1, "passed": 0, "mean_score": 2.0}
    assert stats["story"].__dict__ == {"judged": 0, "passed": 0, "mean_score": None}
    assert set(stats) == {"citations", "grounded", "story"}
