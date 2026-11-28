"""The stage suite (evals/suite.py): subset, prompt-change detection, replay failures, and
replay determinism on the committed cassettes (offline: no model, network, database or
GPU)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.datasets import load_briefs
from evals.gate import compare, load_baseline
from evals.results import render_results
from evals.suite import (
    CASSETTE_DIR,
    SUITE_EVALS,
    PromptChangedError,
    ReplayError,
    load_subset,
    prompt_versions,
    record_command,
    run_suite,
)


def test_subset_follows_its_rule() -> None:
    """The subset file's lists are what its stated rule gives (not hand-picked)."""
    dataset = load_briefs()
    subset = load_subset(dataset=dataset)
    ids = sorted(c.id for c in dataset.cases)
    assert subset.ids("interview", dataset) == ids
    assert list(subset.script) == ids[::2]
    durations = {c.id: c.truth.get("duration_s") for c in dataset.cases}
    assert list(subset.storyboard) == [i for i in subset.script if (durations[i] or 99) <= 20]


def test_subset_checked_against_dataset(tmp_path: Path) -> None:
    dataset = load_briefs()
    bad = tmp_path / "s.yaml"
    bad.write_text(
        "subset: s\nversion: 1\ndataset: interview-briefs@v2\ninterview: all\n"
        "script: [nope]\nstoryboard: []\n"
    )
    with pytest.raises(ValueError, match="unknown cases"):
        load_subset(bad, dataset)
    bad.write_text(
        "subset: s\nversion: 1\ndataset: interview-briefs@v1\ninterview: all\n"
        "script: []\nstoryboard: []\n"
    )
    with pytest.raises(ValueError, match="is a subset of interview-briefs@v1"):
        load_subset(bad, dataset)


def _fake_cassette(folder: Path, name: str, prompts: dict[str, str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"model": "ollama/qwen3:8b", "effort": "none", "prompts": prompts}
    data = {"source": "recorded", "meta": meta, "interactions": []}
    (folder / f"{name}.json").write_text(json.dumps(data))


async def test_changed_prompt_names_prompt_versions_and_command(tmp_path: Path) -> None:
    current = prompt_versions("script")
    recorded = {**current, "script/write": "0000000000000000"}
    _fake_cassette(tmp_path, "script", recorded)
    with pytest.raises(PromptChangedError) as caught:
        await run_suite(evals=["script"], cassette_dir=tmp_path, echo=lambda _: None)
    text = str(caught.value)
    assert "script/write: recorded @0000000000000000" in text
    assert f"the prompt file is now @{current['script/write']}" in text
    assert record_command("script") in text
    assert "--extra ml" in record_command("script")
    assert "showrunner gate" in text
    # the unchanged prompts are not listed
    assert "script/critic" not in text


async def test_every_changed_prompt_is_named_before_anything_runs(tmp_path: Path) -> None:
    _fake_cassette(
        tmp_path, "interview", {**prompt_versions("interview"), "interview/question": "x"}
    )
    _fake_cassette(
        tmp_path, "storyboard", {**prompt_versions("storyboard"), "storyboard/shots": "y"}
    )
    with pytest.raises(PromptChangedError) as caught:
        await run_suite(
            evals=["interview", "storyboard"], cassette_dir=tmp_path, echo=lambda _: None
        )
    text = str(caught.value)
    assert "interview/question: recorded @x" in text
    assert "storyboard/shots: recorded @y" in text
    assert "--record --only interview --only storyboard" in text


async def test_missing_cassette_says_how_to_record(tmp_path: Path) -> None:
    with pytest.raises(ReplayError, match="--record --only interview"):
        await run_suite(evals=["interview"], cassette_dir=tmp_path, echo=lambda _: None)


async def test_request_not_in_cassette_fails_the_replay(tmp_path: Path) -> None:
    """Every prompt at its recorded version but the requests differ (here: nothing was
    recorded): the replay fails after the eval instead of scoring the failed calls."""
    _fake_cassette(tmp_path, "interview", prompt_versions("interview"))
    with pytest.raises(ReplayError, match="not in the cassette, although every prompt"):
        await run_suite(evals=["interview"], cassette_dir=tmp_path, echo=lambda _: None)


@pytest.fixture(scope="module")
def committed_cassettes() -> None:
    missing = [n for n in SUITE_EVALS if not (CASSETTE_DIR / f"{n}.json").exists()]
    assert not missing, f"committed cassettes missing: {missing}"


async def test_two_replays_give_identical_tables(committed_cassettes: None, tmp_path: Path) -> None:
    # gathered reports come from a fixed (empty) folder: in a shared tree another job may
    # write a report between the two runs; gathering is tested on its own
    first = await run_suite(echo=lambda _: None, gathered_from=tmp_path)
    second = await run_suite(echo=lambda _: None, gathered_from=tmp_path)
    assert render_results(first) == render_results(second)
    assert first.to_json() == second.to_json()
    # the replay reproduces the recorded baseline exactly (zero cost, no model)
    gate = compare(first, load_baseline())
    assert not gate.failed
    assert all(f.kind == "ok" for f in gate.findings), [f.message for f in gate.findings]
    assert all(row[3] == "$0.0000" for row in first.calls)
