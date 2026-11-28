"""evals/failures.py: the failure-analysis counts, on small hand-made inputs and on the
committed files (whose totals the reports state)."""

from __future__ import annotations

import json
from typing import Any

from evals.failures import (
    KEYFRAMES_REPORT,
    MANIFEST,
    STORYBOARD_REPORT,
    best_failing_causes,
    finished_run_outcomes,
    labelset_by_scale,
    load_json,
    narration_split_shapes,
    render,
    storyboard_by_length,
)

GATE = {
    "min_alignment": 0.1,
    "min_character_ratio": 0.8,
    "min_style_ratio": 0.55,
    "require_detection": False,
}


def scores(alignment: float, ratio: float | None = 0.9, detected: bool = True) -> dict[str, Any]:
    chars = (
        []
        if ratio is None
        else [
            {
                "name": "Pip",
                "similarity": ratio,
                "ratio": ratio,
                "reference_mean": 1.0,
                "detected": detected,
                "query": "fox",
                "box": None,
            }
        ]
    )
    return {
        "artifact": "a" * 64,
        "prompt": "a fox",
        "alignment": alignment,
        "aesthetic": 5.0,
        "characters": chars,
        "style": {"similarity": 0.9, "ratio": 0.9, "reference_mean": 1.0},
    }


def shot(sid: str, status: str, s: dict[str, Any], attempts: int = 1) -> dict[str, Any]:
    return {"id": sid, "status": status, "scores": s, "attempts": attempts, "characters": ["Pip"]}


def test_best_failing_causes_regate_the_accepted_keyframe() -> None:
    report = {
        "stamp": {"gate": json.dumps(GATE)},
        "cases": [
            {
                "id": "c1",
                "shots": [
                    shot("s1", "passed", scores(0.9)),
                    shot("s2", "failed", scores(0.01), attempts=2),
                    shot("s3", "failed", scores(0.9, ratio=0.5)),
                    shot("s4", "failed", scores(0.01, ratio=0.5), attempts=2),
                ],
            }
        ],
    }
    got = {s.shot: (s.cause, s.revised) for s in best_failing_causes(report)}
    assert got == {
        "s2": ("alignment only", True),
        "s3": ("identity only", False),
        "s4": ("alignment and identity", True),
    }


def item(scale: str, kind: str, alignment: float, ratio: float, rank: float) -> dict[str, Any]:
    return {
        "scale": scale,
        "characters": [{"name": "Pip", "kind": kind}],
        "current": {"scores": scores(alignment, ratio), "extra": {"alignment_rank": rank}},
    }


def test_labelset_by_scale_and_kind() -> None:
    manifest = {
        "items": [
            item("close", "human", 0.9, 0.5, 1.0),
            item("close", "animal", 0.01, 0.9, 1.0),
            item("wide", "human", 0.01, 0.9, 0.5),
        ]
    }
    got = labelset_by_scale(manifest)
    close, wide = got["scale"]["close"], got["scale"]["wide"]
    assert (close.items, close.alignment_fail, close.alignment_fail_rank1) == (2, 1, 1)
    assert (close.characters, close.identity_fail) == (2, 1)
    assert (wide.alignment_fail, wide.alignment_fail_rank1) == (1, 0)
    assert got["kind"]["human"].identity_fail == 1
    assert got["kind"]["animal"].identity_fail == 0


def test_storyboard_by_length_splits_at_60_seconds() -> None:
    report = {
        "cases": [
            {
                "brief_duration_s": 30,
                "passed_first": False,
                "passed_final": True,
                "round_problems": [{"1": ["a", "b"]}, {"2": []}],
            },
            {
                "brief_duration_s": 90,
                "passed_first": False,
                "passed_final": False,
                "round_problems": [{"1": ["a"], "2": ["b"]}, {"1": ["c"]}],
            },
        ]
    }
    got = storyboard_by_length(report)
    short, long_ = got["brief <= 60 s"], got["brief > 60 s"]
    assert (short.cases, short.passed_final, short.problems_first, short.problems_final) == (
        1,
        1,
        2,
        0,
    )
    assert (long_.passed_final, long_.problems_first, long_.problems_final) == (0, 2, 1)


def test_committed_files_give_the_reported_totals() -> None:
    """The totals the committed reports state, recomputed from their files."""
    keyframes = load_json(KEYFRAMES_REPORT)
    shots = best_failing_causes(keyframes)
    assert len(shots) == keyframes["summary"]["best_failing"] == 12
    groups = labelset_by_scale(load_json(MANIFEST))
    assert sum(r.items for r in groups["scale"].values()) == 180
    assert {k: r.items for k, r in groups["scale"].items()} == {
        "close": 61,
        "medium": 49,
        "wide": 70,
    }
    story = load_json(STORYBOARD_REPORT)
    lengths = storyboard_by_length(story)
    assert sum(r.cases for r in lengths.values()) == 30
    assert sum(r.passed_final for r in lengths.values()) == story["summary"]["passed_final"]
    kinds_first = sum(story["summary"]["problem_kinds_first"].values())
    assert sum(r.problems_first for r in lengths.values()) == kinds_first
    runs = finished_run_outcomes()
    assert len(runs) == 6
    assert all(r.keyframes == 6 for r in runs)
    assert "# Failure counts" in render()


def test_narration_split_shapes() -> None:
    def msg(want: str, got: str) -> str:
        return (
            "the shots' narration, joined in order, must be the scene's narration word for "
            f"word: {want!r}; the shots say {got!r}"
        )

    report = {
        "cases": [
            {
                "round_problems": [
                    {
                        "1": [
                            msg("A fox runs.", "a fox runs a fox runs"),
                            msg("", "the camera pulls back"),
                            msg("A fox runs.", "a fox runs home"),
                            msg("A fox runs.", "a fox"),
                            "a scene's duration is wrong",
                        ]
                    },
                    {"1": [msg('It\'s "her" day.', "it's her day it's her day")]},
                ]
            }
        ]
    }
    got = narration_split_shapes(report)
    assert got["round 1"] == {
        "scene narration repeated": 1,
        "scene has no narration, shots add some": 1,
        "longer (other words added)": 1,
        "shorter (words dropped)": 1,
    }
    assert got["offered"] == {"scene narration repeated": 1}
    committed = narration_split_shapes(load_json(STORYBOARD_REPORT))
    story = load_json(STORYBOARD_REPORT)["summary"]
    assert sum(committed["round 1"].values()) == story["problem_kinds_first"]["narration split"]
    assert sum(committed["offered"].values()) == story["problem_kinds_final"]["narration split"]
    assert "message not parsed" not in committed["round 1"]
