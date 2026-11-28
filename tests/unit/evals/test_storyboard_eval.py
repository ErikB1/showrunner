"""The storyboard eval end to end, offline: the stage on ``ScriptedModel`` over a tiny
script report (one case passes at once, one needs a feedback round, one has no script),
and the report's denominators, rounds and problem kinds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evals.run import Resources, run_evals
from evals.storyboard import load_scripts, problem_kind
from kit.llm.factory import build_model
from kit.testing import ScriptedModel
from tests.unit.evals.test_script_evals import write_briefs
from tests.unit.studio.test_storyboard import SCRIPT, responder, shots


def write_scripts(path: Path) -> Path:
    script = SCRIPT.model_dump(mode="json")
    cases = [
        {"id": "a-accepted", "script": script},
        {"id": "b-max-rounds", "script": script},
        {"id": "c-plot-fails", "script": None},  # the script stage failed for this case
    ]
    path.write_text(json.dumps({"eval": "script", "cases": cases}), encoding="utf-8")
    return path


async def test_storyboard_report(tmp_path: Path) -> None:
    seen: dict[str, int] = {}

    def answer(scene: int, round_: int) -> dict[str, Any]:
        # The second case's first drawing of scene 2 is two seconds short.
        seen[f"{scene}/{round_}"] = seen.get(f"{scene}/{round_}", 0) + 1
        if scene == 2 and round_ == 1 and seen["2/1"] == 2:
            return shots(2, duration_s=3)
        return shots(scene)

    model = ScriptedModel([responder(answer=answer)] * 20, provider="ollama", model="qwen3:8b")
    async with build_model(model) as setup:
        resources = Resources(
            model=setup.model,
            ledger=setup.ledger,
            model_label="ollama/qwen3:8b (scripted)",
            effort="none",
            briefs_path=write_briefs(tmp_path / "briefs.yaml"),
            scripts_path=write_scripts(tmp_path / "script-report.json"),
        )
        [(report, md, js)] = await run_evals(["storyboard"], resources, out_dir=tmp_path)
    assert md.name.startswith("storyboard-ollama-qwen3-8b-scripted-")
    assert report.summary["cases"] == 3
    assert report.summary["with_script"] == 2
    assert report.summary["offered"] == 2
    assert (report.summary["passed_first"], report.summary["passed_final"]) == (1, 2)
    assert report.summary["rounds"] == {1: 1, 2: 1}
    assert report.summary["problem_kinds_first"] == {"scene duration": 1}
    assert report.summary["duration_fit"] == 2
    cases = {c["id"]: c for c in json.loads(js.read_text())["cases"]}
    assert cases["b-max-rounds"]["scenes_rerun"] == 1
    assert cases["a-accepted"]["shot_calls"] == 3
    assert cases["b-max-rounds"]["shot_calls"] == 4
    assert cases["a-accepted"]["max_input_shots"] > 0
    text = md.read_text()
    assert "Denominators: 3 cases chosen; 2 with an approved script in the input report; 2 " in text
    assert "| continuity passed in round 1 (before validator feedback) | 1/2 (50%) |" in text
    assert "| continuity passed on the offered storyboard (after feedback) | 2/2 (100%) |" in text
    assert "c-plot-fails: skipped, no approved script in the input report" in text
    assert "sha256:" in report.stamp["scripts"]
    assert report.stamp["code"].startswith("sha256:")


def test_problem_kinds_and_the_script_loader(tmp_path: Path) -> None:
    assert problem_kind("shots sc01-sh01 and sc01-sh02 have the same framing: a jump cut") == (
        "jump cut"
    )
    assert problem_kind("the shots' narration, joined in order, must be ...") == "narration split"
    assert problem_kind("something new") == "other"
    scripts, digest = load_scripts(write_scripts(tmp_path / "r.json"))
    assert sorted(scripts) == ["a-accepted", "b-max-rounds"]
    assert len(digest) == 12
