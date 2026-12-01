"""The script rubric and faithfulness evals end to end, offline: research → plot → script
on ``ScriptedModel`` and the RAG fakes, three tiny cases (accepted in round 1; max rounds
after a code rejection; the plot call fails), one pipeline run shared by both reports."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from evals.datasets import ASKABLE_FIELDS
from evals.run import Resources, run_evals
from kit.llm.factory import build_model
from kit.testing import ScriptedModel, json_reply, refusal, reply
from studio.rag import FakeReranker
from tests.unit.studio.stage_fakes import BRIEF, HITS, MemoryIndex
from tests.unit.studio.test_plot import OUTLINE
from tests.unit.studio.test_script import GOOD, draft, verdict

RESEARCH_DONE = reply("Nothing to add.")


def write_briefs(path: Path) -> Path:
    truth = BRIEF.model_dump(mode="json", exclude={"request"})
    base = {
        "note": "n",
        "request": BRIEF.request,
        "stated": list(ASKABLE_FIELDS),
        "truth": truth,
        "answers": {},
    }
    data = {
        "dataset": "interview-briefs",
        "version": 2,
        "cases": [{**base, "id": i} for i in ("c-plot-fails", "a-accepted", "b-max-rounds")],
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


async def test_script_and_faithfulness_reports_from_one_run(tmp_path: Path) -> None:
    outline = json_reply(OUTLINE)
    model = ScriptedModel(
        [
            # each case starts with the research agent (the default mode), which answers
            # at once: code hands on the fixed searches' passages
            # a-accepted: accepted in round 1
            RESEARCH_DONE,
            outline,
            draft(*GOOD),
            verdict(),
            # b-max-rounds: no citations (code rejects), then the critic fails "grounded" twice
            RESEARCH_DONE,
            outline,
            draft([], [], []),
            draft(*GOOD),
            verdict("grounded"),
            draft(*GOOD),
            verdict("grounded"),
            # c-plot-fails
            RESEARCH_DONE,
            refusal(),
        ],
        provider="ollama",
        model="qwen3:8b",
    )
    async with build_model(model) as setup:
        resources = Resources(
            model=setup.model,
            ledger=setup.ledger,
            model_label="ollama/qwen3:8b (scripted)",
            effort="none",
            index=MemoryIndex(HITS),
            reranker=FakeReranker(),
            embedder_name="fake-embedder",
            index_label="in-memory",
            briefs_path=write_briefs(tmp_path / "briefs.yaml"),
        )
        written = await run_evals(["script", "faithfulness"], resources, out_dir=tmp_path)
    model.assert_exhausted()  # one pipeline run fed both reports

    (script, s_md, s_json), (faith, f_md, _) = written
    assert s_md.name.startswith("script-ollama-qwen3-8b-scripted-")
    assert f_md.name.startswith("faithfulness-ollama-qwen3-8b-scripted-")

    cases = {c["id"]: c for c in json.loads(s_json.read_text())["cases"]}
    accepted, maxed, failed = cases["a-accepted"], cases["b-max-rounds"], cases["c-plot-fails"]
    assert (accepted["outcome"], accepted["rounds"], accepted["ledger_calls"]) == (
        "accepted",
        1,
        4,  # the research agent, the outline, the draft, the verdict
    )
    assert (maxed["outcome"], maxed["rounds"]) == ("max_rounds", 3)
    assert [r["critic_called"] for r in maxed["round_records"]] == [False, True, True]
    assert maxed["round_records"][0]["failed"] == ["citations"]
    assert maxed["open_problems"]
    assert failed["outcome"] == "plot failed"
    assert "refusal" in failed["error"]

    s = script.summary
    assert (s["cases"], s["offered"], s["rounds"], s["rounds_rejected_by_code"]) == (3, 2, 4, 1)
    assert s["outcomes"] == {"accepted": 1, "max_rounds": 1, "plot failed": 1}
    grounded = s["criteria_best_round"]["grounded"]
    assert (grounded["judged"], grounded["passed"]) == (2, 1)
    assert s["criteria_best_round"]["citations"]["judged"] == 2
    md = s_md.read_text()
    for needle in (
        "interview-briefs@v2 (3 of 3 cases",
        "research/agent@",
        "script/write@",
        "script/critic@",
        "script/rubric@",
        "| grounded | critic model (uncalibrated) | 2 | 1/2 (50%) |",
        "| citations | code | 2 | 2/2 (100%) |",
        "| loop outcome: accepted (needs the critic's uncalibrated pass) | 1/3 (33%) |",
        "- **code**: sha256:",
        "| stage failure: plot failed | 1/3 (33%) |",
        "| rounds rejected by code (critic model not called) | 1/4 (25%) |",
        "| citations | 1/4 (25%) |",
        "| lengths | 0/4 (0%) |",
        "| rounds left unjudged (the critic call failed) | 0/4 (0%) |",
        "| lengths | code | 2 | 2/2 (100%) |",
        "not calibrated against human labels",
    ):
        assert needle in md, needle

    f = faith.summary
    assert f["offered"] == 2
    assert f["citations"]["citations_valid"] == f["citations"]["citations"] == 6
    assert f["citations"]["scenes_cited"] == f["citations"]["scenes"] == 6
    assert f["grounded"] == {"judged": 2, "passed": 1, "mean_score": 3.0}
    fmd = f_md.read_text()
    assert "| citation validity: cited numbers that are retrieved passages | 6/6 (100%) |" in fmd
    assert "does not measure" in fmd


async def test_limit_runs_the_first_cases_by_id(tmp_path: Path) -> None:
    model = ScriptedModel(
        [RESEARCH_DONE, json_reply(OUTLINE), draft(*GOOD), verdict()],
        provider="ollama",
        model="qwen3:8b",
    )
    async with build_model(model) as setup:
        resources = Resources(
            model=setup.model,
            ledger=setup.ledger,
            model_label="m",
            index=MemoryIndex(HITS),
            reranker=FakeReranker(),
            briefs_path=write_briefs(tmp_path / "b.yaml"),
            limit=1,
        )
        [(report, md, _)] = await run_evals(["script"], resources, out_dir=tmp_path)
    assert [c["id"] for c in report.cases] == ["a-accepted"]
    assert "(1 of 3 cases, the first 1 by id;" in md.read_text()
