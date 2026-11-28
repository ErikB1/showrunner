"""The keyframes eval offline: the committed storyboards on the fake image provider, the
offline scorers and the offline test model; the report's numbers add up."""

from __future__ import annotations

from pathlib import Path

from evals.datasets import case_brief, load_briefs
from evals.keyframes import (
    DEFAULT_STORYBOARDS,
    KeyframesRun,
    _is_person,
    failure_kind,
    headline,
    load_storyboards,
    run_keyframes_eval,
)
from evals.report import write_report
from kit.artifacts import FilesystemArtifactStore
from kit.llm.factory import build_model
from kit.llm.ledger import Ledger
from kit.runtime import AGENT_LEDGER_LABELS
from serve.offline import (
    OfflineEmbedder,
    offline_images,
    offline_model,
    offline_price_table,
    offline_scorer,
)
from studio.media import MemoryJobStore
from studio.stages.keyframes import KeyframesConfig


async def test_the_eval_runs_the_stage_in_lockstep_and_reports_pass_rates(
    tmp_path: Path,
) -> None:
    ledger = Ledger(table=offline_price_table(), index_labels=AGENT_LEDGER_LABELS)
    setup = build_model(offline_model(), ledger=ledger)
    store = FilesystemArtifactStore(tmp_path / "artifacts")
    boards, _ = load_storyboards(DEFAULT_STORYBOARDS)
    report = await run_keyframes_eval(
        KeyframesRun(
            model=setup.model,
            ledger=ledger,
            images=offline_images(),
            scorer=offline_scorer(store),
            jobs=MemoryJobStore(),
            artifacts=store,
            dataset=load_briefs(),
            model_label="offline/offline-interview",
            image_label="fake",
            limit=2,
            config=KeyframesConfig(long_side=24),
        )
    )
    shots = len(boards["b01-vague-fox"].shots) + len(boards["b02-vague-bakery"].shots)
    s = report.summary
    assert s["storyboards"] == 2
    assert s["shots"] == shots
    assert s["passed_final"] + s["best_failing"] + s["no_keyframe"] == shots
    assert s["passed_first"] <= s["passed_final"]
    assert s["fixed_by_revision"] <= s["retried"] <= s["failed_first"]
    assert s["revision_calls"] == s["retried"]
    assert s["trajectory_held"] == {"scored_before_accepted": 2}
    assert [c["id"] for c in report.cases] == ["b01-vague-fox", "b02-vague-bakery"]
    assert report.cases[1]["size"] == "18x18"  # b02 is 1:1
    md, js = write_report(report, tmp_path)
    text = md.read_text()
    assert "Gate pass rate and the effect of retries" in text
    assert f"{shots} shots in 2 storyboards" in text
    assert "This run against an earlier one" not in text
    assert js.exists()
    # the before / after table against an earlier report: identical numbers for this one
    head = headline(report.cases)
    assert head["shots passing after retries"].startswith(f"{s['passed_final']}/{shots}")
    again = await run_keyframes_eval(
        KeyframesRun(
            model=setup.model,
            ledger=ledger,
            images=offline_images(),
            scorer=offline_scorer(store),
            jobs=MemoryJobStore(),
            artifacts=store,
            dataset=load_briefs(),
            model_label="offline/offline-interview",
            image_label="fake",
            limit=2,
            config=KeyframesConfig(long_side=24),
            compare=js,
            compare_identity=OfflineEmbedder("offline-compare"),
        )
    )
    (table,) = [t for t in again.tables if t.title == "This run against an earlier one"]
    assert all(row[1] == row[2] for row in table.rows)
    # the identity features side by side: the scorer's and the compared ones
    (ids,) = [t for t in again.tables if t.title.startswith("Identity features side by side")]
    assert [r[0].split(" (")[0] for r in ids.rows] == ["offline-embedder", "offline-compare"]
    assert ids.rows[0][1] == ids.rows[1][1]  # the same crops for both


def test_person_characters_by_detector_query() -> None:
    for query in ("woman", "young woman", "old man", "Young boy"):
        assert _is_person(query), query
    for query in ("red fox", "yellow piggy bank", "manatee", None, ""):
        assert not _is_person(query), query


def test_failure_kinds() -> None:
    assert failure_kind("the image does not match the prompt well (...)") == "alignment"
    assert failure_kind("Pip does not look like the character references (...)") == "character"
    assert failure_kind("the visual style drifts from the style references") == "style"
    assert failure_kind("something else") == "other"


def test_case_selection_by_length() -> None:
    from evals.keyframes import select_cases

    dataset = load_briefs()
    chosen, excluded = select_cases(dataset, max_seconds=30, per_duration=1)
    seconds = [case_brief(c).duration_s for c in chosen]
    assert len(set(seconds)) == len(seconds)  # one per length
    assert max(seconds) <= 30
    assert len(chosen) + len(excluded) == len(dataset.cases)
    long = {c.id for c in dataset.cases if case_brief(c).duration_s > 30}
    assert long  # the dataset has briefs above 30 s, so the option has work to do
    assert long <= set(excluded)
    assert all("longer than --max-seconds 30" in excluded[cid] for cid in long)
    first, _ = select_cases(dataset, limit=2)
    assert [c.id for c in first] == sorted(c.id for c in dataset.cases)[:2]


def test_every_dataset_case_has_a_script_and_a_storyboard_in_the_input_reports() -> None:
    # The storyboard and keyframes evals skip a dataset case missing from their input
    # report; the v1 reports (30 cases) must cover every case of the current dataset.
    from evals.storyboard import DEFAULT_SCRIPTS, load_scripts

    ids = {c.id for c in load_briefs().cases}
    assert ids <= set(load_scripts(DEFAULT_SCRIPTS)[0])
    assert ids <= set(load_storyboards(DEFAULT_STORYBOARDS)[0])
