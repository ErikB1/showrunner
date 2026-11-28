"""Pairwise versions and Bradley-Terry: hand-computed fits, ties, degenerate graphs, the
brief bootstrap, and the comparisons on the fake VLM."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pytest

from evals.pairwise import (
    Comparison,
    PairCharacter,
    PairShot,
    PairVersion,
    PairwiseSet,
    bootstrap_bt,
    bradley_terry,
    comparisons,
    image_pairs,
    judge_pairs,
    load_pair_calls,
    pairwise_report,
)
from evals.report import render_markdown
from studio.scoring.vlm import FakeVLM, VlmJudge, _image_key


def comps(*spec: tuple[str, str, str, int], group: str = "g") -> list[Comparison]:
    out = []
    for i, j, result, k in spec:
        out += [Comparison(group, "s", i, j, result)] * k  # type: ignore[arg-type]
    return out


def rel(fit, a: str, b: str) -> float:
    return fit.log_strength[a] - fit.log_strength[b]


# =========================================================================== Bradley-Terry


def test_two_players_ratio_is_the_win_ratio() -> None:
    fit = bradley_terry(["A", "B"], comps(("A", "B", "i", 3), ("A", "B", "j", 1)))
    assert fit.status == "ok"
    assert rel(fit, "A", "B") == pytest.approx(math.log(3))
    assert fit.win_probability("A", "B") == pytest.approx(0.75)


def test_ties_are_half_wins() -> None:
    # A: 1 win + 2 ties = 2 win weight; B: 2 ties = 1 -> strength ratio 2
    fit = bradley_terry(["A", "B"], comps(("A", "B", "i", 1), ("A", "B", "tie", 2)))
    assert rel(fit, "A", "B") == pytest.approx(math.log(2))


def test_three_player_chain_hand_computed() -> None:
    # A-B 2:1, B-C 2:1, A and C never meet. Score equations: 2 = 3 pA/(pA+pB) -> pA = 2 pB;
    # 1 = 3 pC/(pB+pC) -> pB = 2 pC; B: 3 = 3(1/3) + 3(2/3) holds.
    fit = bradley_terry(
        ["A", "B", "C"],
        comps(("A", "B", "i", 2), ("A", "B", "j", 1), ("B", "C", "i", 2), ("B", "C", "j", 1)),
    )
    assert fit.status == "ok"
    assert rel(fit, "A", "B") == pytest.approx(math.log(2), abs=1e-8)
    assert rel(fit, "B", "C") == pytest.approx(math.log(2), abs=1e-8)
    assert rel(fit, "A", "C") == pytest.approx(math.log(4), abs=1e-8)
    assert sum(fit.log_strength.values()) == pytest.approx(0, abs=1e-9)  # type: ignore[union-attr]


def test_a_cycle_is_a_draw() -> None:
    fit = bradley_terry(
        ["A", "B", "C"], comps(("A", "B", "i", 1), ("B", "C", "i", 1), ("C", "A", "i", 1))
    )
    assert all(v == pytest.approx(0, abs=1e-9) for v in fit.log_strength.values())  # type: ignore[union-attr]


def test_no_wins_has_no_finite_mle_and_the_prior_makes_one() -> None:
    c = comps(("A", "B", "i", 2))
    fit = bradley_terry(["A", "B"], c)
    assert fit.status == "no-finite-mle"
    assert fit.log_strength is None
    assert "no wins or ties: B" in fit.detail
    assert "never beaten or tied: A" in fit.detail
    assert math.isnan(fit.win_probability("A", "B"))
    # one virtual tie: A 2 + 0.5, B 0.5 over 3 comparisons -> ratio 5
    reg = bradley_terry(["A", "B"], c, pseudo_ties=1.0)
    assert reg.status == "ok"
    assert rel(reg, "A", "B") == pytest.approx(math.log(5))


def test_a_group_that_never_loses_to_the_rest() -> None:
    fit = bradley_terry(
        ["A", "B", "C"],
        comps(("A", "B", "i", 1), ("A", "B", "j", 1), ("A", "C", "i", 1), ("B", "C", "i", 1)),
    )
    assert fit.status == "no-finite-mle"
    assert "no wins or ties: C" in fit.detail


def test_disconnected_graph_is_reported() -> None:
    fit = bradley_terry(
        ["A", "B", "C", "D"],
        comps(("A", "B", "i", 1), ("A", "B", "j", 1), ("C", "D", "i", 1), ("C", "D", "j", 1)),
    )
    assert fit.status == "disconnected"
    assert fit.log_strength is None
    assert fit.components == (("A", "B"), ("C", "D"))
    # a version never compared at all is its own component
    assert bradley_terry(["A", "B", "C"], comps(("A", "B", "tie", 1))).status == "disconnected"


def test_bootstrap_resamples_whole_briefs() -> None:
    c = comps(("A", "B", "i", 3), group="g1") + comps(("A", "B", "j", 3), group="g2")
    ci = bootstrap_bt(["A", "B"], c, reference="A", reps=2000, pseudo_ties=1.0)
    # resamples: {g1,g1}: A 6 + 0.5 vs B 0.5 over 7 -> B - A = -ln 13; {g2,g2}: +ln 13
    assert ci["B"][0] == pytest.approx(-math.log(13))
    assert ci["B"][1] == pytest.approx(math.log(13))
    assert ci["A"] == (0.0, 0.0)
    one = bootstrap_bt(["A", "B"], comps(("A", "B", "i", 3), group="g1"), reference="A", reps=50)
    assert one["B"][0] == pytest.approx(one["B"][1])  # one brief: nothing to resample
    assert all(math.isnan(x) for x in bootstrap_bt(["A", "B"], [], reference="A")["B"])


# =========================================================================== comparisons


def _d(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


NAMES = {_d(n): n for n in ["ref"] + [f"{c}{i}" for c in "xyz" for i in range(1, 5)]}


def _version(name: str, passed: bool = False) -> PairVersion:
    return PairVersion(digest=_d(name), attempt=1, candidate=0, aesthetic=5.0, gate_passed=passed)


def _set() -> PairwiseSet:
    def shot(case: str, sid: str, a: str, b: str, c: str) -> PairShot:
        return PairShot(
            case=case,
            shot=sid,
            prompt=f"prompt {sid}",
            characters=[PairCharacter(name="Pip", reference=_d("ref"))],
            versions={"A": _version(a), "B": _version(b), "C": _version(c, True)},
        )

    return PairwiseSet(
        created="2026-11-28",
        source={"report_date": "test"},
        versions={"A": "first", "B": "aesthetic", "C": "gate"},
        shots=[
            shot("b1", "s1", "x1", "x1", "x1"),  # all identical: no comparison
            shot("b1", "s2", "x2", "y2", "y2"),  # B == C: one image pair, two comparisons
            shot("b2", "s3", "x3", "y3", "z3"),  # three distinct pairs
            shot("b3", "s4", "x4", "x4", "z4"),
        ],
    )


def _images(pset: PairwiseSet, root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for d in pset.all_digests():
        (root / f"{d}.png").write_bytes(NAMES[d].encode())
    return root


def test_identical_images_are_not_comparisons(tmp_path: Path) -> None:
    pset = _set()
    assert [len(image_pairs(s)) for s in pset.shots] == [0, 1, 3, 1]
    img = _images(pset, tmp_path / "img")
    path = tmp_path / "v.jsonl"
    fake = FakeVLM(answer=lambda text, keys: "A")
    assert judge_pairs(VlmJudge(fake), pset, path=path, images=img) == 10
    assert judge_pairs(VlmJudge(fake), pset, path=path, images=img) == 0  # stored, reused
    t = comparisons(pset, load_pair_calls(path, pset, model="fake-vlm"))
    assert t.identical == {("A", "B"): 2, ("A", "C"): 1, ("B", "C"): 2}
    # an always-"A" judge picks by position: every comparison is a tie
    assert len(t.comparisons) == 7
    assert {c.result for c in t.comparisons} == {"tie"}


def test_a_real_preference_wins_in_both_orders(tmp_path: Path) -> None:
    pset = _set()
    img = _images(pset, tmp_path / "img")
    # the judge prefers the gate's image (the "y"/"z" names) whichever position it is in
    liked = {_image_key(n.encode()) for n in ("y2", "z3", "z4")}

    def answer(text: str, keys: list[str]) -> str:
        a, b = keys[-2], keys[-1]
        return "A" if a in liked else "B" if b in liked else "A"

    path = tmp_path / "v.jsonl"
    judge_pairs(VlmJudge(FakeVLM(answer=answer)), pset, path=path, images=img)
    calls = load_pair_calls(path, pset, model="fake-vlm")
    t = comparisons(pset, calls)
    by = {(c.shot, c.i, c.j): c.result for c in t.comparisons}
    assert by[("b1/s2", "A", "B")] == "j"
    assert by[("b1/s2", "A", "C")] == "j"
    assert by[("b2/s3", "A", "C")] == "j"
    assert by[("b2/s3", "B", "C")] == "j"
    assert by[("b2/s3", "A", "B")] == "tie"  # neither liked: position decides -> tie
    report = pairwise_report(pset, calls, model="fake-vlm", reps=200)
    s = report.summary
    assert s["pairs"]["A-C"]["wins_second"] == 3
    assert s["pairs"]["A-C"]["identical"] == 1
    assert s["order_swap"]["pairs"] == 5
    assert s["order_swap"]["calls"] == 10
    # C never loses or ties: no finite MLE, said so; the regularised fit ranks C first
    assert s["bradley_terry"]["mle"]["status"] == "no-finite-mle"
    reg = s["bradley_terry"]["regularised"]["rel"]
    assert reg["C"] > reg["B"] >= reg["A"] - 1e-9
    md = render_markdown(report)
    assert "uncalibrated" in md
    assert "none (no-finite-mle)" in md


def test_stale_pair_calls_are_not_reused(tmp_path: Path) -> None:
    pset = _set()
    img = _images(pset, tmp_path / "img")
    path = tmp_path / "v.jsonl"
    judge_pairs(VlmJudge(FakeVLM()), pset, path=path, images=img)
    assert len(load_pair_calls(path, pset, model="fake-vlm")) == 10
    assert load_pair_calls(path, pset, model="other") == {}
    assert load_pair_calls(path, pset, model="fake-vlm", rubric="x") == {}
    changed = pset.model_copy(
        update={"shots": [s.model_copy(update={"prompt": "new"}) for s in pset.shots]}
    )
    assert load_pair_calls(path, changed, model="fake-vlm") == {}
    # an unparseable reply leaves the pair out, counted
    path2 = tmp_path / "v2.jsonl"
    judge_pairs(VlmJudge(FakeVLM(answer=lambda t, k: "Both")), pset, path=path2, images=img)
    t = comparisons(pset, load_pair_calls(path2, pset, model="fake-vlm"))
    assert not t.comparisons
    assert sum(t.unparseable.values()) == 7


def test_a_position_driven_judge_is_flagged_and_probabilities_debias(tmp_path: Path) -> None:
    from studio.scoring.vlm import Reply

    pset = _set()
    img = _images(pset, tmp_path / "img")
    liked = {_image_key(n.encode()) for n in ("y2", "z3", "z4")}

    def answer(text: str, keys: list[str]) -> Reply:
        # always says A, but its probabilities lean 0.1 toward the liked image on top of a
        # 0.7 first-position preference
        a = 0.7 + (0.1 if keys[-2] in liked else -0.1 if keys[-1] in liked else 0.0)
        return Reply("A", {"a": a, "b": 1 - a}, 0.9)

    path = tmp_path / "v.jsonl"
    judge_pairs(VlmJudge(FakeVLM(answer=answer)), pset, path=path, images=img)
    report = pairwise_report(pset, load_pair_calls(path, pset, model="fake-vlm"), reps=50)
    s = report.summary
    assert s["position_driven"] is True
    assert s["order_swap"]["first_picked"] == 10
    # position-averaged: the gate's (liked) image gets 0.6 against A in every comparison
    assert s["graded"]["A-C"]["mean_p_second"] == pytest.approx(0.6)
    assert s["graded"]["A-C"]["n"] == 3
    md = render_markdown(report)
    assert "POSITION-DRIVEN" in md
    assert "NOT that the versions are equal" in md
