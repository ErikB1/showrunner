"""The output cap of a stage call: the stage's own cap on a small-window model (the local
qwen3:8b, whose recorded cassettes carry those caps), a larger one on a hosted model."""

from __future__ import annotations

import pytest

from kit.llm.capabilities import ModelCapabilities
from kit.testing import SCRIPTED_CAPABILITIES, ScriptedModel, json_reply
from studio.stages.common import (
    LARGE_WINDOW_MAX_OUTPUT_TOKENS,
    SMALL_CONTEXT_WINDOW,
    output_cap,
)
from studio.stages.plot import PlotStage
from studio.stages.research import ResearchStage
from tests.unit.studio.stage_fakes import BRIEF, retriever
from tests.unit.studio.test_plot import OUTLINE
from tests.unit.studio.test_script import GOOD, draft, outline, pause, start, verdict

LOCAL = SCRIPTED_CAPABILITIES.model_copy(update={"context_window": 4096, "max_output_tokens": 3072})
"""The scripted capabilities with the local model's window (qwen3:8b on Ollama)."""


def caps(context_window: int, max_output_tokens: int) -> ModelCapabilities:
    return SCRIPTED_CAPABILITIES.model_copy(
        update={"context_window": context_window, "max_output_tokens": max_output_tokens}
    )


@pytest.mark.parametrize(
    ("window", "max_out", "expected"),
    [
        (4096, 3072, 600),
        (SMALL_CONTEXT_WINDOW, 8192, 600),
        (SMALL_CONTEXT_WINDOW + 1, 32_000, LARGE_WINDOW_MAX_OUTPUT_TOKENS),
        (200_000, 32_000, LARGE_WINDOW_MAX_OUTPUT_TOKENS),
        (200_000, 4000, 4000),
    ],
)
def test_output_cap_follows_the_context_window(window: int, max_out: int, expected: int) -> None:
    model = ScriptedModel([], capabilities=caps(window, max_out))
    assert output_cap(model, 600) == expected


@pytest.mark.parametrize(
    ("capabilities", "expected"),
    [(LOCAL, 600), (SCRIPTED_CAPABILITIES, LARGE_WINDOW_MAX_OUTPUT_TOKENS)],
    ids=["small window", "large window"],
)
async def test_the_plot_call_is_capped_by_the_window(
    capabilities: ModelCapabilities, expected: int
) -> None:
    research = await ResearchStage(retriever()).research(BRIEF)
    model = ScriptedModel([json_reply(OUTLINE)], capabilities=capabilities)
    await PlotStage(model).outline(BRIEF, research)
    [sent] = model.original_requests
    assert sent.max_output_tokens == expected


@pytest.mark.parametrize(
    ("capabilities", "expected"),
    [
        (LOCAL, [600, 1400, 800]),
        (SCRIPTED_CAPABILITIES, [LARGE_WINDOW_MAX_OUTPUT_TOKENS] * 3),
    ],
    ids=["small window", "large window"],
)
async def test_the_writer_and_critic_calls_are_capped_by_the_window(
    capabilities: ModelCapabilities, expected: list[int]
) -> None:
    model = ScriptedModel([outline(), draft(*GOOD), verdict()], capabilities=capabilities)
    await pause(await start(model))
    assert [r.metadata["prompt"] for r in model.original_requests] == [
        "plot/outline",
        "script/write",
        "script/critic",
    ]
    assert [r.max_output_tokens for r in model.original_requests] == expected
