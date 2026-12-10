"""Plot stage: a short plot outline from the brief and the research passages.

One structured-output call (:class:`~studio.schemas.PlotOutline`: a title, a logline and
a few beats; the prompt asks for at most :func:`max_beats`), on the prompt file
``plot/outline``. The prompt holds the brief as JSON and the research stage's rendered
reference block (the same ``[n]`` numbering the script will cite), so it stays well
inside a 4,096-token context.
The outline is the script writer's plan; the script stage's writer/critic loop and the
approval gate are where it is judged.

In a pipeline
-------------
``parent.add_node("plot", stage.as_node())``. State in: ``run_id``, ``interview_result``
(see :mod:`studio.stages.common`), ``research_result``; state out: ``plot_result``
(:class:`PlotResult` as JSON). The node does not pause; re-running it after a crash pays
for its one call again.

Accounting
----------
The call runs with ``RunContext(run_id=..., stage="plot", labels=prompt.labels())``, so
its request metadata carries the run id, ``stage: plot`` and the prompt's name and version.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict

from kit.agents import Agent
from kit.llm.adapters.base import ChatModel
from kit.llm.types import Effort, Usage
from kit.prompts import FilePromptSource, PromptSource
from kit.runtime import Budget, BudgetScope, EventSink, RunContext, new_id
from studio.budgets import RunBudgets
from studio.schemas import CreativeBrief, PlotOutline
from studio.stages.common import Tally, brief_from_state, output_cap, prompt_ref, stage_input
from studio.stages.interview import PromptRef
from studio.stages.research import ResearchResult

__all__ = [
    "OUTLINE_PROMPT",
    "PROMPT_DIR",
    "STAGE",
    "PlotChannels",
    "PlotError",
    "PlotResult",
    "PlotStage",
    "brief_json",
    "max_beats",
]

STAGE = "plot"
PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
OUTLINE_PROMPT = "plot/outline"
_CALL_BUDGET = Budget(max_turns=1, max_seconds=300)
_MAX_OUTPUT_TOKENS = 600
"""An outline is a title, a logline and at most eight one-sentence beats (~350 tokens)."""


def max_beats(duration_s: int) -> int:
    """About one beat per 10 seconds, three to eight."""
    return max(3, min(8, duration_s // 10))


def brief_json(brief: CreativeBrief) -> str:
    """The brief as compact JSON for a prompt."""
    return brief.model_dump_json()


class PlotError(RuntimeError):
    """The outline call ended without a usable answer (refusal, invalid output after the
    repair retry, model error). Continuing the run re-runs the node."""


class PlotResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    outline: PlotOutline
    run_id: str
    stage: Literal["plot"] = STAGE
    usage: Usage
    model_calls: int
    prompts: list[PromptRef]


class PlotChannels(TypedDict, total=False):
    """The pipeline channel the plot node writes."""

    plot_result: dict[str, Any] | None


class PlotStage:
    """The plot outline on ``model`` (see the module docstring)."""

    def __init__(
        self,
        model: ChatModel,
        *,
        prompts: PromptSource | None = None,
        effort: Effort | None = None,
        sinks: Sequence[EventSink] = (),
        budgets: RunBudgets | None = None,
    ) -> None:
        """``effort``: as for :class:`~studio.stages.interview.InterviewStage` (``"none"``
        for a thinking local model). ``budgets``: see :mod:`studio.budgets`."""
        self.budgets = budgets
        source = prompts if prompts is not None else FilePromptSource(PROMPT_DIR)
        self.outline_prompt = source.get(OUTLINE_PROMPT)
        self.agent = Agent(
            name="plot-outline",
            model=model,
            output_schema=PlotOutline,
            effort=effort,
            max_output_tokens=output_cap(model, _MAX_OUTPUT_TOKENS),
            budget=_CALL_BUDGET,
            sinks=sinks,
        )

    async def outline(
        self,
        brief: CreativeBrief,
        research: ResearchResult,
        *,
        run_id: str | None = None,
        budget: BudgetScope | None = None,
    ) -> PlotResult:
        run = run_id or research.run_id or new_id("run-")
        prompt = self.outline_prompt.render(
            brief=brief_json(brief),
            passages=research.rendered,
            duration_s=brief.duration_s,
            max_beats=max_beats(brief.duration_s),
        )
        context = RunContext(run_id=run, stage=STAGE, labels=prompt.labels(), budget_parent=budget)
        result = await self.agent.run(prompt.text, context=context)
        if self.budgets is not None:
            self.budgets.check_stop(result.stop, budget, STAGE)
        if not result.completed or result.output is None:
            raise PlotError(
                f"{self.agent.name}: the model call stopped ({result.stop_reason}) without a "
                f"usable answer{f': {result.error}' if result.error else ''}"
            )
        tally = Tally()
        tally.add(result, prompt_ref(prompt))
        return PlotResult(
            outline=PlotOutline.model_validate(result.output),
            run_id=run,
            usage=tally.usage,
            model_calls=tally.model_calls,
            prompts=tally.prompts,
        )

    def as_node(self) -> Any:
        """The stage as a node function for a pipeline graph (see the module docstring)."""

        async def plot(state: Mapping[str, Any]) -> dict[str, Any]:
            brief = brief_from_state(state)
            research = stage_input(state, "research_result", ResearchResult)
            scope = self.budgets.scope(state, STAGE) if self.budgets is not None else None
            result = await self.outline(brief, research, run_id=state.get("run_id"), budget=scope)
            return {"plot_result": result.model_dump(mode="json")}

        return plot
