"""The plot stage on ``ScriptedModel``: one structured call from the brief and the passages."""

from __future__ import annotations

from typing import Any

import pytest

from kit.prompts import FilePromptSource
from kit.testing import ScriptedModel, json_reply, refusal
from studio.stages.plot import (
    OUTLINE_PROMPT,
    PROMPT_DIR,
    PlotError,
    PlotResult,
    PlotStage,
    max_beats,
)
from studio.stages.research import ResearchStage
from tests.unit.studio.stage_fakes import BRIEF, interview_result, retriever

OUTLINE: dict[str, Any] = {
    "title": "The Key at the Docks",
    "logline": "A detective cat follows the lighthouse beam to a lost key.",
    "beats": [
        "Rain on the docks; Inspector Whiskers searches.",
        "The lighthouse beam reveals a glint in a puddle.",
        "He finds the key and the beam moves on.",
    ],
}


async def test_the_outline_comes_from_the_brief_and_the_rendered_passages() -> None:
    research = await ResearchStage(retriever()).research(BRIEF, run_id="run-3")
    model = ScriptedModel([json_reply(OUTLINE)])
    result = await PlotStage(model).outline(BRIEF, research)

    assert result.outline.title == OUTLINE["title"]
    assert len(result.outline.beats) == 3
    assert (result.run_id, result.stage, result.model_calls) == ("run-3", "plot", 1)
    assert result.usage.total_tokens > 0
    [request] = model.requests
    text = request.messages[-1].text
    assert research.rendered in text
    assert BRIEF.model_dump_json() in text
    assert f"at most {max_beats(30)} beats" in text
    version = FilePromptSource(PROMPT_DIR).get(OUTLINE_PROMPT).version
    md = request.metadata
    assert (md["stage"], md["run_id"], md["prompt"], md["prompt_version"]) == (
        "plot",
        "run-3",
        OUTLINE_PROMPT,
        version,
    )
    assert [(p.name, p.version) for p in result.prompts] == [(OUTLINE_PROMPT, version)]


async def test_a_refusal_raises_plot_error() -> None:
    research = await ResearchStage(retriever()).research(BRIEF)
    with pytest.raises(PlotError, match="refusal"):
        await PlotStage(ScriptedModel([refusal()])).outline(BRIEF, research)


async def test_an_outline_with_one_beat_is_invalid_output() -> None:
    research = await ResearchStage(retriever()).research(BRIEF)
    bad = {**OUTLINE, "beats": ["only one"]}
    model = ScriptedModel([json_reply(bad), json_reply(bad)])  # the repair retry fails too
    with pytest.raises(PlotError):
        await PlotStage(model).outline(BRIEF, research)


async def test_the_node_reads_research_and_writes_plot_result() -> None:
    research = await ResearchStage(retriever()).research(BRIEF, run_id="run-4")
    node = PlotStage(ScriptedModel([json_reply(OUTLINE)])).as_node()
    out = await node(
        {
            "run_id": "run-4",
            "interview_result": interview_result(run_id="run-4"),
            "research_result": research.model_dump(mode="json"),
        }
    )
    result = PlotResult.model_validate(out["plot_result"])
    assert result.outline.logline == OUTLINE["logline"]
    assert result.run_id == "run-4"


@pytest.mark.parametrize(("duration", "beats"), [(5, 3), (30, 3), (60, 6), (180, 8)])
def test_max_beats(duration: int, beats: int) -> None:
    assert max_beats(duration) == beats
