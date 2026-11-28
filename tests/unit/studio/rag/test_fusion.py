"""Reciprocal-rank fusion on hand-computed lists."""

from __future__ import annotations

import pytest

from studio.rag import RRF_K, reciprocal_rank_fusion


def test_constant_is_the_standard_60() -> None:
    assert RRF_K == 60


def test_scores_match_the_formula() -> None:
    dense = ["a", "b", "c"]
    lexical = ["c", "a", "d"]
    fused = dict(reciprocal_rank_fusion([dense, lexical]))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert fused["b"] == pytest.approx(1 / 62)
    assert fused["c"] == pytest.approx(1 / 63 + 1 / 61)
    assert fused["d"] == pytest.approx(1 / 63)


def test_order_rewards_agreement_over_one_list_head() -> None:
    # "t" is second in both lists; each list's winner is missing from the other list.
    dense = ["x", "t", "p", "q"]
    lexical = ["y", "t", "r", "s"]
    ranked = [item for item, _ in reciprocal_rank_fusion([dense, lexical])]
    assert ranked[0] == "t"  # 2/62 = 0.03226 > 1/61 = 0.01639
    assert ranked[1:3] == ["x", "y"]  # tie on 1/61: better best rank, then first seen


def test_head_of_one_list_beats_agreement_far_down() -> None:
    # x: 1/61 + 1/64 = 0.03202 < t: 2/62 = 0.03226, but x: 1/61 + 1/63 = 0.03227 > t.
    assert reciprocal_rank_fusion([["x", "t"], ["y", "t", "z", "x"]])[0][0] == "t"
    assert reciprocal_rank_fusion([["x", "t"], ["y", "t", "x"]])[0][0] == "x"


def test_custom_k_changes_the_balance() -> None:
    # With k = 0 the head of a list dominates: x = 1/1, t = 1/2 + 1/2.
    fused = reciprocal_rank_fusion([["x", "t"], ["t", "y"]], k=0)
    assert dict(fused) == {"t": pytest.approx(1.5), "x": pytest.approx(1.0), "y": 0.5}


def test_ties_break_by_best_rank_then_first_seen() -> None:
    fused = reciprocal_rank_fusion([["a", "b"], ["c", "d"]])
    assert [item for item, _ in fused] == ["a", "c", "b", "d"]


def test_empty_lists_and_duplicates() -> None:
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
    fused = dict(reciprocal_rank_fusion([["a", "a", "b"]]))
    assert fused == {"a": pytest.approx(1 / 61), "b": pytest.approx(1 / 63)}
