"""The CI gate's comparison (evals/gate.py) and the results table (evals/results.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evals.gate import (
    BASELINE_PATH,
    baseline_from,
    compare,
    load_baseline,
    render_gate,
    tolerance,
    write_baseline,
)
from evals.results import (
    PENDING,
    Gathered,
    Metric,
    SuiteResults,
    can_fail,
    gate_status,
    gather_reports,
    load_results,
    render_results,
    write_results,
)


def results(*metrics: Metric, prompts: tuple[str, ...] = ("script/write@aaa",)) -> SuiteResults:
    return SuiteResults(
        suite="stage",
        tier="cheap",
        stamp={
            "model": "ollama/qwen3:8b (effort none)",
            "subset": "s@v1",
            "prompts": list(prompts),
        },
        metrics=list(metrics),
    )


def m(name: str, k: int, n: int, **kw: Any) -> Metric:
    return Metric("e", name, f"label of {name}", k, n, **kw)


# ---------------------------------------------------------------------- tolerance


@pytest.mark.parametrize(
    ("k", "n", "expected"),
    [(21, 21, 3), (20, 21, 4), (11, 11, 3), (4, 4, 3), (0, 4, 3), (160, 168, 9), (0, 0, 0)],
)
def test_tolerance_values(k: int, n: int, expected: int) -> None:
    assert tolerance(k, n) == expected


def test_tolerance_at_ceiling_is_at_least_one_case() -> None:
    assert all(tolerance(n, n) >= 1 for n in range(1, 200))
    assert all(tolerance(0, n) >= 1 for n in range(1, 200))


# ---------------------------------------------------------------------- compare


def test_unchanged_passes() -> None:
    run = results(m("a", 18, 21), m("b", 3, 40, higher_is_better=False))
    gate = compare(run, baseline_from(run))
    assert not gate.failed
    assert [f.kind for f in gate.findings] == ["ok", "ok"]
    assert "GATE PASSED: 2 baseline metrics" in render_gate(gate)


def test_tolerance_edges() -> None:
    base = baseline_from(results(m("a", 18, 21)))
    tol = base["metrics"]["a"]["tolerance"]
    at_edge = compare(results(m("a", 18 - tol, 21)), base)
    beyond = compare(results(m("a", 18 - tol - 1, 21)), base)
    assert not at_edge.failed
    assert at_edge.findings[0].kind == "ok"
    assert beyond.failed
    assert beyond.findings[0].kind == "regression"


def test_regression_message_names_metric_and_values() -> None:
    base = baseline_from(results(m("script.round1_code_pass", 10, 11)))
    gate = compare(results(m("script.round1_code_pass", 2, 11)), base)
    text = render_gate(gate)
    assert gate.failed
    assert "REGRESSION script.round1_code_pass" in text
    assert "10/11 (91%) -> 2/11 (18%)" in text
    assert "GATE FAILED: 1 of 1" in text


def test_lower_is_better_direction() -> None:
    base = baseline_from(results(m("bad", 2, 40, higher_is_better=False, fixed_denominator=False)))
    worse = compare(
        results(m("bad", 20, 40, higher_is_better=False, fixed_denominator=False)), base
    )
    better = compare(
        results(m("bad", 0, 40, higher_is_better=False, fixed_denominator=False)), base
    )
    assert worse.failed
    assert worse.findings[0].kind == "regression"
    assert not better.failed
    assert better.findings[0].kind == "ok"  # 2 -> 0 is within tolerance


def test_improvement_is_reported_with_update_command(tmp_path: Path) -> None:
    base = baseline_from(results(m("a", 40, 100)))
    gate = compare(results(m("a", 90, 100)), base)
    text = render_gate(gate, results_path=tmp_path / "r.json")
    assert not gate.failed
    assert gate.findings[0].kind == "improvement"
    assert "IMPROVEMENT a" in text
    assert f"showrunner gate --update-baseline --results {tmp_path / 'r.json'}" in text


def test_missing_metric_fails() -> None:
    base = baseline_from(results(m("a", 50, 100), m("b", 50, 100)))
    gate = compare(results(m("a", 50, 100)), base)
    assert gate.failed
    assert [f.kind for f in gate.of("missing")] == ["missing"]
    assert "MISSING b" in render_gate(gate)


def test_changed_fixed_denominator_fails() -> None:
    base = baseline_from(results(m("a", 10, 11)))
    gate = compare(results(m("a", 10, 10)), base)
    assert gate.failed
    assert gate.findings[0].kind == "denominator"
    assert "not comparable" in render_gate(gate)


def test_variable_denominator_compared_by_rate() -> None:
    base = baseline_from(results(m("r", 10, 40, fixed_denominator=False)))
    same_rate = compare(results(m("r", 5, 20, fixed_denominator=False)), base)
    assert not same_rate.failed
    assert same_rate.findings[0].kind == "ok"
    zero = compare(results(m("r", 0, 0, fixed_denominator=False)), base)
    assert zero.failed
    assert zero.findings[0].kind == "denominator"


def test_ungated_metrics_are_not_in_the_baseline() -> None:
    base = baseline_from(results(m("a", 50, 100), m("shown", 1, 10, gated=False)))
    assert list(base["metrics"]) == ["a"]
    gate = compare(results(m("a", 50, 100), m("shown", 0, 10, gated=False)), base)
    assert not gate.failed


def test_new_gated_metric_is_reported_not_failed() -> None:
    base = baseline_from(results(m("a", 50, 100)))
    gate = compare(results(m("a", 50, 100), m("b", 1, 10)), base)
    assert not gate.failed
    assert gate.of("new")[0].name == "b"


def test_changed_prompt_is_noted() -> None:
    base = baseline_from(results(m("a", 50, 100)))
    gate = compare(results(m("a", 50, 100), prompts=("script/write@bbb",)), base)
    assert any("script/write@aaa -> @bbb" in n for n in gate.notes)


def test_baseline_round_trip(tmp_path: Path) -> None:
    run = results(m("a", 50, 100))
    path = write_baseline(run, tmp_path / "b.json")
    data = json.loads(path.read_text())
    assert data["metrics"]["a"] == {
        "label": "label of a",
        "numerator": 50,
        "denominator": 100,
        "higher_is_better": True,
        "fixed_denominator": True,
        "tolerance": tolerance(50, 100),
    }


# ---------------------------------------------------------------------- results table


def test_results_table_has_denominators_pending_and_gathered(tmp_path: Path) -> None:
    run = results(m("a", 50, 100), m("b", 0, 0, gated=False))
    run.gathered = [
        Gathered(
            "keyframes", "needs the GPU", "evals/reports/k.md", "2026-11-27", "K", [["x", "1/2"]]
        ),
        Gathered("judges", "needs hand labels"),
    ]
    text = render_results(run)
    assert "| e | label of a | 50/100 (50%) | higher | yes | `a` |" in text
    assert "0/0" in text
    assert "| keyframes | x | 1/2 | `evals/reports/k.md`, 2026-11-27 | needs the GPU |" in text
    assert "| judges | no committed report yet |" in text
    assert "## Not done yet" in text
    for p in PENDING:
        assert f"| {p.what} | {p.waiting_for} |" in text
    md, js = write_results(run, tmp_path)
    assert md.name == "stage-cheap.md"
    assert md.read_text() == text
    again = load_results(js)
    assert again.metrics == run.metrics
    assert again.gathered == run.gathered


def _report(folder: Path, stem: str, eval_name: str, date: str, table: str) -> None:
    (folder / f"{stem}.json").write_text(json.dumps({"eval": eval_name, "stamp": {"date": date}}))
    (folder / f"{stem}.md").write_text(
        f"# Title {stem}\n\n- **date**: {date}\n\n## Summary\n\n{table}\n"
    )


def test_gather_takes_latest_dated_report_and_skips_variants(tmp_path: Path) -> None:
    two_col = "| metric | value |\n|---|---|\n| pass | 3/4 (75%) |\n| fail | 1/4 |"
    wide = "| ranking | recall@1 | hit@5 |\n|---|---|---|\n| full | 0.8 | 31/32 |"
    _report(tmp_path, "keyframes-m-2026-11-26", "keyframes", "2026-11-26 10:00 UTC", two_col)
    _report(tmp_path, "keyframes-m-2026-11-27", "keyframes", "2026-11-27 10:00 UTC", two_col)
    _report(tmp_path, "keyframes-m-2026-11-28-before-fix", "keyframes", "2026-11-28 10:00 UTC", "")
    _report(tmp_path, "retrieval-x-2026-11-26", "retrieval", "2026-11-26 03:15 UTC", wide)
    got = {
        g.eval: g
        for g in gather_reports(
            (("keyframes", "gpu"), ("retrieval", "ml"), ("matrix", "keys")), tmp_path
        )
    }
    assert got["keyframes"].date == "2026-11-27 10:00 UTC"
    assert got["keyframes"].rows == [["pass", "3/4 (75%)"], ["fail", "1/4"]]
    assert got["retrieval"].rows == [["full", "recall@1 0.8; hit@5 31/32"]]
    assert got["matrix"].report is None
    assert got["matrix"].why == "keys"


def test_gather_committed_reports() -> None:
    """The committed GPU reports are found (keyframes and the scorer validation)."""
    got = {g.eval: g for g in gather_reports()}
    assert got["keyframes"].report is not None
    assert got["keyframes"].rows
    assert got["scoring"].report is not None
    # the scorer validation's headline is its alignment table, not the generation timings
    assert got["scoring"].rows[0][0] == "any other scene prompt"
    assert got["retrieval"].report is not None


# ---------------------------------------------------------------------- metrics that cannot fail


def test_can_fail_at_worst_value() -> None:
    assert not can_fail(m("a", 1, 4))  # tolerance 3: even 0/4 is a drop of 1
    assert not can_fail(m("a", 4, 11))  # tolerance 5: 0/11 is a drop of 4
    assert can_fail(m("a", 4, 4))  # 0/4 is a drop of 4 > 3
    assert can_fail(m("a", 35, 44))
    assert not can_fail(m("low", 3, 4, higher_is_better=False))  # worst 4/4 is a rise of 1
    assert can_fail(m("low", 0, 4, higher_is_better=False))
    assert not can_fail(m("a", 0, 0))


def test_unfailable_metric_is_left_out_of_the_baseline_and_named() -> None:
    run = results(m("ok", 20, 21), m("weak", 1, 4))
    base = baseline_from(run)
    assert list(base["metrics"]) == ["ok"]
    assert "weak" in base["not_gated"]
    assert "could never fail" in base["not_gated"]["weak"]
    gate = compare(results(m("ok", 20, 21), m("weak", 0, 4)), base)
    assert not gate.failed
    assert not gate.of("new")  # known as not gated, not reported as new
    assert any(n.startswith("not gated: weak") for n in gate.notes)
    assert gate_status(m("weak", 1, 4)) == "no: cannot fail at this size (tolerance 3 of 4)"
    assert gate_status(m("ok", 20, 21)) == "yes"
    assert gate_status(m("shown", 20, 21, gated=False)) == "no"


def test_every_gated_metric_of_the_committed_baseline_can_fail() -> None:
    """Each metric in the committed baseline fails the gate at its worst value."""
    base = load_baseline(BASELINE_PATH)
    assert base["metrics"]
    for name, b in base["metrics"].items():
        k, n = b["numerator"], b["denominator"]
        worst = 0 if b["higher_is_better"] else n
        run = results(Metric("e", name, b["label"], worst, n, b["higher_is_better"]))
        one = {**base, "metrics": {name: b}}
        assert compare(run, one).failed, f"{name} ({k}/{n}, tolerance {b['tolerance']}) cannot fail"


def _summary_report(folder: Path, stem: str, eval_name: str, summary: dict[str, Any]) -> None:
    stamp = {"date": "2026-11-27 21:42 UTC"}
    payload = {"eval": eval_name, "stamp": stamp, "summary": summary}
    (folder / f"{stem}.json").write_text(json.dumps(payload))
    table = "| measure | value |\n|---|---|\n| first table row | 1/2 |"
    (folder / f"{stem}.md").write_text(f"# {stem}\n\n## First\n\n{table}\n")


VLM_SUMMARY: dict[str, Any] = {
    "items": 180,
    "label_set_items": 180,
    "yes_share": {"alignment": [146, 180], "acceptable": [356, 356]},
    "non_discriminating": ["acceptable"],
    "order_swap": {"identity": {"flips": 78, "both_parsed": 240}},
    "unparseable": {"alignment": [0, 180], "acceptable": [1, 356]},
    "hand_labels": False,
}
PAIRWISE_SUMMARY: dict[str, Any] = {
    "position_driven": True,
    "order_swap": {"pairs": 43, "parsed": 86, "first_picked": 86, "both_parsed": 43, "flips": 43},
    "bradley_terry": {"comparisons": 74, "regularised": {"rel": {"A": 0.0, "B": 0.0}}},
}


def test_vlm_judge_and_pairwise_headlines_come_from_the_json_summary(tmp_path: Path) -> None:
    _summary_report(tmp_path, "vlm-judge-m-2026-11-27", "vlm-judge", VLM_SUMMARY)
    _summary_report(tmp_path, "pairwise-m-2026-11-27", "pairwise", PAIRWISE_SUMMARY)
    got = {g.eval: g for g in gather_reports((("vlm-judge", "gpu"), ("pairwise", "gpu")), tmp_path)}
    vlm = {r[0]: r[1] for r in got["vlm-judge"].rows}
    assert vlm["items judged"] == "180/180 (100%)"
    assert vlm["'acceptable' answered yes, of the calls"] == "356/356 (100%) (NOT DISCRIMINATING)"
    assert vlm["'alignment' answered yes, of the calls"] == "146/180 (81%)"
    assert vlm["identity order-swap flips"] == "78/240 (32%)"
    assert vlm["unparseable answers"] == "1/536 (0%)"
    assert vlm["Cohen's kappa against the hand labels"] == "waiting for the hand labels"
    pair = {r[0]: r[1] for r in got["pairwise"].rows}
    assert pair["comparisons (distinct image pairs)"] == "74 (43)"
    assert pair["first position picked, of the parsed calls"] == "86/86 (100%)"
    assert pair["order-swap flips, of the pairs"] == "43/43 (100%)"
    assert pair["Bradley-Terry"] == "could not tell the versions apart (position-driven)"


def test_summary_of_another_shape_falls_back_to_the_table(tmp_path: Path) -> None:
    _summary_report(tmp_path, "pairwise-m-2026-11-27", "pairwise", {"something": "else"})
    (got,) = gather_reports((("pairwise", "gpu"),), tmp_path)
    assert got.rows == [["first table row", "1/2"]]


def test_committed_vlm_and_pairwise_reports_are_gathered_with_their_outcome() -> None:
    got = {g.eval: g for g in gather_reports()}
    vlm = {r[0]: r[1] for r in got["vlm-judge"].rows}
    assert "NOT DISCRIMINATING" in vlm["'acceptable' answered yes, of the calls"]
    assert vlm["Cohen's kappa against the hand labels"] == "waiting for the hand labels"
    pair = {r[0]: r[1] for r in got["pairwise"].rows}
    assert "position-driven" in pair["Bradley-Terry"]
    assert got["pairwise"].why == "needs the GPU (the VLM)"
    assert "hand labels" in got["judges"].why


def _stage(quality: list[list[Any]], errors: int = 0, error: str | None = None) -> dict[str, Any]:
    case_errors = [{"id": f"b{i}", "error": "AuthError: 401"} for i in range(errors)]
    return {"quality": quality, "error": error, "case_errors": case_errors, "calls": 3}


MATRIX_SUMMARY: dict[str, Any] = {
    "providers": {
        "ollama/qwen3:8b": {
            "status": "ran",
            "dollars": "0",
            "stages": {
                "interview": _stage([["brief fields", 46, 48], ["valid brief", 6, 6]]),
                "script": _stage(
                    [["offered scripts passing all code checks", 2, 4], ["script offered", 4, 4]],
                    errors=1,
                ),
                "storyboard": _stage([], error="no scripts"),
            },
        },
        "openai/gpt-6-luna": {
            "status": "failed: every case ended in an error: AuthError: 401",
            "dollars": "0",
            "stages": {"interview": _stage([["brief fields", 0, 48]], errors=6)},
        },
        "anthropic/claude-haiku-5-5": {
            "status": "not run: no API key (ANTHROPIC_API_KEY)",
            "dollars": "0",
            "stages": {},
        },
    }
}


def test_the_matrix_headline_names_each_count_with_its_own_denominator(tmp_path: Path) -> None:
    _summary_report(tmp_path, "matrix-providers-2026-12-10", "matrix", MATRIX_SUMMARY)
    (got,) = gather_reports((("matrix", "keys"),), tmp_path)
    rows = dict(got.rows)
    assert rows["ollama/qwen3:8b"] == (
        "status ran; interview: brief fields 46/48 (96%); script: offered scripts passing all "
        "code checks 2/4 (50%), script offered 4/4 (100%); storyboard: failed; cases ended in "
        "an error 1; dollars $0.0000"
    )
    assert rows["openai/gpt-6-luna"] == (
        "status failed: every case ended in an error: AuthError: 401; cases ended in an "
        "error 6; dollars $0.0000"
    )
    assert rows["anthropic/claude-haiku-5-5"] == "status not run: no API key (ANTHROPIC_API_KEY)"


def test_the_committed_matrix_report_is_gathered_without_an_ambiguous_offered_count() -> None:
    (matrix,) = [g for g in gather_reports() if g.eval == "matrix"]
    for provider, value in matrix.rows:
        assert "; offered " not in value, provider  # the report table's "...; offered" header
        if value.startswith("status ran"):
            assert "script offered for approval " in value, provider
