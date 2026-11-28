"""The keyframe gate: pass / fail with reasons, relative thresholds, best candidate."""

from __future__ import annotations

import json
from typing import Any

import pytest

from studio.scoring import (
    CandidateScores,
    CharacterScore,
    GateConfig,
    StyleScore,
    gate,
)


def char(name: str = "Mira", ratio: float = 1.0, *, detected: bool = True) -> CharacterScore:
    mean = 0.6
    return CharacterScore(
        name=name,
        similarity=ratio * mean,
        ratio=ratio,
        reference_mean=mean,
        detected=detected,
        query="a small red fox",
        box=None,
    )


def cand(
    artifact: str,
    alignment: float = 0.5,
    aesthetic: float = 5.0,
    characters: tuple[CharacterScore, ...] = (),
    style: float | None = None,
) -> CandidateScores:
    return CandidateScores(
        artifact=artifact,
        prompt="p",
        alignment=alignment,
        aesthetic=aesthetic,
        characters=characters,
        style=StyleScore(style * 0.5, style, 0.5) if style is not None else None,
    )


def test_defaults_are_marked_uncalibrated() -> None:
    assert GateConfig().calibrated is False


def test_all_pass_best_is_the_highest_ranked() -> None:
    decision = gate(
        [
            cand("a", alignment=0.3, aesthetic=5.0, characters=(char(ratio=0.9),)),
            cand("b", alignment=0.6, aesthetic=6.0, characters=(char(ratio=1.0),)),
            cand("c", alignment=0.4, aesthetic=4.0, characters=(char(ratio=0.95),)),
        ]
    )
    assert [v.passed for v in decision.verdicts] == [True, True, True]
    assert decision.best == "b"
    assert decision.verdict("b").rank_score == pytest.approx(1.0)
    assert decision.reasons() == []


def test_alignment_floor_fails_with_a_reason() -> None:
    cfg = GateConfig(min_alignment=0.1)
    decision = gate([cand("a", alignment=0.05), cand("b", alignment=0.2)], cfg)
    a = decision.verdict("a")
    assert not a.passed
    (failure,) = a.failures
    assert (failure.check, failure.value, failure.threshold) == ("alignment", 0.05, 0.1)
    assert "uncalibrated" in failure.reason
    assert decision.best == "b"


def test_character_consistency_is_relative_to_the_references() -> None:
    # Same absolute similarity 0.48, judged against references that agree at 0.6 (ratio
    # 0.8) vs references that agree at 0.8 (ratio 0.6): only the first passes.
    loose = CharacterScore("Mira", 0.48, 0.48 / 0.6, 0.6, True, "q", None)
    tight = CharacterScore("Mira", 0.48, 0.48 / 0.8, 0.8, True, "q", None)
    cfg = GateConfig(min_character_ratio=0.75)
    assert gate([cand("a", characters=(loose,))], cfg).best == "a"
    decision = gate([cand("a", characters=(tight,))], cfg)
    assert decision.best is None
    (failure,) = decision.verdict("a").failures
    assert failure.check == "character"
    assert failure.subject == "Mira"
    assert "0.60x" in failure.reason
    assert "Mira does not look like" in failure.reason


def test_each_character_is_checked_and_named() -> None:
    decision = gate([cand("a", characters=(char("Mira", 1.0), char("Otto", 0.5)))])
    (failure,) = decision.verdict("a").failures
    assert failure.subject == "Otto"


def test_detection_is_only_required_when_configured() -> None:
    c = cand("a", characters=(char(detected=False),))
    assert gate([c]).best == "a"
    decision = gate([c], GateConfig(require_detection=True))
    assert decision.best is None
    assert decision.verdict("a").failures[0].check == "detection"
    assert "not found" in decision.reasons()[0]


def test_style_ratio_fails_below_threshold() -> None:
    decision = gate([cand("a", style=0.5), cand("b", style=0.95)])
    assert decision.verdict("a").failures[0].check == "style"
    assert decision.best == "b"


def test_nan_scores_fail() -> None:
    nan = float("nan")
    assert not gate([cand("a", alignment=nan)]).verdicts[0].passed
    assert not gate([cand("a", characters=(char(ratio=nan),))]).verdicts[0].passed
    assert not gate([cand("a", style=nan)]).verdicts[0].passed


def test_no_candidate_passes() -> None:
    decision = gate([cand("a", alignment=0.0), cand("b", alignment=0.001)])
    assert decision.best is None
    assert len(decision.reasons()) == 2


def test_reasons_are_deduplicated_most_frequent_first() -> None:
    low = char("Otto", 0.5)
    decision = gate(
        [
            cand("a", alignment=0.0, characters=(low,)),
            cand("b", alignment=0.5, characters=(low,)),
        ]
    )
    reasons = decision.reasons()
    assert reasons[0].startswith("Otto does not look like")
    assert len(reasons) == 2


def test_a_repeated_artifact_is_judged_not_refused() -> None:
    decision = gate([cand("a", alignment=0.5), cand("a", alignment=0.5), cand("b", alignment=0.0)])
    assert [v.artifact for v in decision.verdicts] == ["a", "a", "b"]
    assert decision.best == "a"


def test_ties_go_to_the_earlier_candidate() -> None:
    assert gate([cand("a"), cand("b")]).best == "a"


def test_rank_ignores_metric_scales() -> None:
    # b wins alignment by a hair, a wins aesthetic by a lot: with equal weights they tie
    # on rank (scale does not matter), and the tie goes to the earlier candidate.
    cfg = GateConfig(weights={"alignment": 1.0, "aesthetic": 1.0})
    decision = gate([cand("a", 0.500, 9.0), cand("b", 0.501, 1.0)], cfg)
    assert decision.verdict("a").rank_score == decision.verdict("b").rank_score
    assert decision.best == "a"


def test_failing_candidates_are_never_best_even_if_ranked_higher() -> None:
    cfg = GateConfig(min_alignment=0.02, weights={"alignment": 0.1, "aesthetic": 1.0})
    decision = gate([cand("a", alignment=0.01, aesthetic=9.0), cand("b", alignment=0.03)], cfg)
    assert decision.verdict("a").rank_score > decision.verdict("b").rank_score
    assert decision.best == "b"


@pytest.mark.parametrize(
    ("candidates", "message"),
    [
        ([], "no candidates"),
        ([cand("a", characters=(char(),)), cand("b")], "same characters"),
        ([cand("a", style=1.0), cand("b")], "same characters"),
    ],
)
def test_invalid_input(candidates: list[Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        gate(candidates)


def test_decision_is_json() -> None:
    decision = gate([cand("a", alignment=0.0, characters=(char(),), style=1.0)])
    data = json.loads(json.dumps(decision.as_json()))
    assert data["best"] is None
    assert data["config"]["calibrated"] is False
    assert data["verdicts"][0]["failures"][0]["check"] == "alignment"
