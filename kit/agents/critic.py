"""Evaluator–optimizer: a writer drafts, a critic judges, the writer revises, bounded.

>>> loop = WriterCritic(writer, critic, rubric=SCRIPT_RUBRIC, max_rounds=3)
>>> result = await loop.run("Write a 30-second noir script about ...", context=ctx)
>>> result.outcome, result.best

Two kinds of critic, one loop
-----------------------------
* **An agent and a rubric** (writer/critic). The rubric is a typed list of criteria;
  the critic agent must have ``output_schema=Verdict`` (or a subclass) and returns, per
  criterion, a 1–5 score, pass/fail and notes, plus concrete revision notes. The answer
  is validated with Pydantic (out-of-range scores included) with the adapter's one repair
  retry; a critic that still answers invalidly, refuses or errors ends the loop with a
  typed outcome. Default acceptance: every rubric criterion is judged and passed (a
  criterion the critic skipped counts as failed, score 0); pass ``accept=`` for another
  rule. A draft's score is the mean over the rubric's criteria.
* **A deterministic validator** (the plan's continuity validator): a plain function
  ``draft -> list of problems`` (sync or async). No model call for the check; accepted
  when the list is empty; the problems are the revision notes; score ``-len(problems)``.

The loop
--------
Round ``n`` runs the writer (round 1: the task; later rounds: the task, the previous
draft and the critic's notes), then the critic. Stop on acceptance, or after
``max_rounds`` drafts, or when the writer or critic run does not complete. Each writer
and critic run is a fresh run (bounded context: the writer sees its last draft and the
notes, not the whole history), so they can be different models or tiers.

=====================  ===========================================================
outcome                ``best``
=====================  ===========================================================
``accepted``           the accepted draft
``max_rounds``         the best-scoring judged draft (the earliest of equal scores)
``budget``             a writer / critic run stopped on a budget (``max_turns``,
                       ``budget_*``) ...
``failed``             ... or stopped otherwise (refusal, invalid output, model
                       error, ...). Both: the best judged draft so far; if none was
                       judged, the draft the critic did not finish judging (None if
                       the writer stopped in round 1)
=====================  ===========================================================

``stop`` / ``stopped_by`` say which run ended the loop early and why; ``rounds`` is the
history (draft, verdict, notes, score, accepted per round). Errors the agent loop
treats as bugs, and exceptions from a validator, propagate.

Budgets, ledger labels, events
------------------------------
Every writer and critic run gets ``context`` (``run_id``, ``stage``, sinks, a
``budget_parent`` scope such as the stage's budget) with the label ``refine_round``
added, so the ledger and the event stream attribute each call to the run, the stage,
the agent (writer / critic) and the round. Inside another agent's tool the runs nest
under it (one event tree; tokens and dollars count against the parent). A budget trip
in any run stops the loop with outcome ``budget``.

Using it in a graph
-------------------
:meth:`WriterCritic.run` is a plain coroutine: await it directly, or inside a LangGraph
node (``async def script(state): r = await loop.run(state["task"]); return {...}``).
:class:`RefineResult` is a Pydantic model, so ``r.model_dump(mode="json")`` can go into
checkpointed graph state. The loop keeps no checkpoint of its own: a node that is
re-run after a crash starts the loop again. Writer and critic run on throwaway threads,
so agents whose tools pause (approval, questions) are rejected up front.

**Put an approval gate in its own node.** Do not call ``interrupt()`` in the node that
calls ``loop.run()``. LangGraph resumes a node by running it again from the top, so
resuming would run the whole loop again: it pays for every writer and critic call a
second time, and the new draft can differ from the one the human approved. Return the
result from this node, then ask for approval in the next node, which reads the stored
draft from the graph state.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic_core import to_jsonable_python

from kit.agents.loop import Agent, AgentResult, StopReason
from kit.agents.subagent import may_pause
from kit.llm.types import dumps_json
from kit.runtime.context import RunContext
from kit.runtime.events import StopInfo

__all__ = [
    "Criterion",
    "CriterionScore",
    "RefineOutcome",
    "RefineResult",
    "RefineRound",
    "Rubric",
    "Validator",
    "Verdict",
    "WriterCritic",
]

Validator = Callable[[Any], Sequence[str] | Awaitable[Sequence[str]]]
"""A deterministic check: the draft → a list of problems (empty: accepted)."""

ROUND_LABEL = "refine_round"

_BUDGET_STOPS = frozenset(
    {
        StopReason.MAX_TURNS,
        StopReason.BUDGET_TOKENS,
        StopReason.BUDGET_DOLLARS,
        StopReason.BUDGET_TIME,
    }
)


# =========================================================================== rubric


class Criterion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    description: str
    """What the critic checks, concretely enough to pass or fail a draft."""


class Rubric(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    criteria: list[Criterion] = Field(min_length=1)

    @field_validator("criteria")
    @classmethod
    def _unique(cls, v: list[Criterion]) -> list[Criterion]:
        names = [c.name for c in v]
        if len(set(names)) != len(names):
            raise ValueError(f"criterion names must be unique: {names}")
        return v

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.criteria]

    def render(self) -> str:
        return "\n".join(f"- {c.name}: {c.description}" for c in self.criteria)


class CriterionScore(BaseModel):
    """The critic's judgement of one criterion."""

    model_config = ConfigDict(extra="forbid")

    criterion: str = Field(description="The criterion's name, exactly as in the rubric.")
    score: int = Field(ge=1, le=5, description="1 = fails badly, 5 = excellent.")
    passed: bool = Field(description="Whether the draft meets this criterion as it stands.")
    notes: str = Field(description="What is wrong (or right), concretely.")


class Verdict(BaseModel):
    """The critic agent's structured answer (use as its ``output_schema``)."""

    model_config = ConfigDict(extra="forbid")

    scores: list[CriterionScore] = Field(description="One entry per rubric criterion.")
    revision_notes: list[str] = Field(
        description="Concrete changes the writer should make; empty if none are needed."
    )

    def by_criterion(self) -> dict[str, CriterionScore]:
        return {s.criterion: s for s in self.scores}


# =========================================================================== results


class RefineOutcome(StrEnum):
    ACCEPTED = "accepted"
    MAX_ROUNDS = "max_rounds"
    BUDGET = "budget"
    FAILED = "failed"


class RefineRound(BaseModel):
    """One draft and its judgement."""

    round: int
    draft: Any
    verdict: Verdict | None = None
    """The critic agent's verdict (None for a validator, or if the critic failed)."""
    notes: list[str] = Field(default_factory=lambda: [])
    """What the writer is told to fix (the critic's notes, or the validator's problems)."""
    score: float | None = None
    """None: not judged (the critic failed)."""
    accepted: bool = False


class RefineResult(BaseModel):
    outcome: RefineOutcome
    best: Any
    best_round: int | None
    rounds: list[RefineRound]
    stop: StopInfo | None = None
    """For ``budget`` / ``failed``: the stop of the run that ended the loop."""
    stopped_by: str | None = None
    """For ``budget`` / ``failed``: that run's agent name."""


# =========================================================================== the loop


class WriterCritic:
    """A bounded writer → critic → revise loop (see the module docstring)."""

    def __init__(
        self,
        writer: Agent,
        critic: Agent | Validator,
        *,
        rubric: Rubric | None = None,
        max_rounds: int = 3,
        accept: Callable[[Verdict], bool] | None = None,
    ) -> None:
        if max_rounds < 1:
            raise ValueError("max_rounds must be >= 1")
        if isinstance(critic, Agent):
            if rubric is None:
                raise ValueError("a critic agent needs a rubric")
            schema = critic.output_schema
            if schema is None or schema.model is None or not issubclass(schema.model, Verdict):
                raise ValueError(f"critic {critic.name!r} needs output_schema=Verdict")
        elif rubric is not None or accept is not None:
            raise ValueError("rubric= and accept= apply to a critic agent, not a validator")
        for agent in (writer, critic):
            if isinstance(agent, Agent) and may_pause(agent):
                raise ValueError(
                    f"agent {agent.name!r} has tools that pause (approval or questions); "
                    "the writer/critic loop cannot answer them"
                )
        self.writer = writer
        self.critic = critic
        self.rubric = rubric
        self.max_rounds = max_rounds
        self.accept = accept

    async def run(self, task: str, *, context: RunContext | None = None) -> RefineResult:
        rounds: list[RefineRound] = []
        previous: str | None = None
        notes: list[str] = []
        for n in range(1, self.max_rounds + 1):
            ctx = _with_round(context, n)
            written = await self.writer.run(_writer_prompt(task, previous, notes), context=ctx)
            if not written.completed:
                return _stopped(rounds, written, self.writer.name)
            draft = written.output if self.writer.output_schema is not None else written.text
            text = _as_text(draft)
            if isinstance(self.critic, Agent):
                assert self.rubric is not None
                prompt = _critic_prompt(task, self.rubric, text)
                judged = await self.critic.run(prompt, context=ctx)
                if not judged.completed:
                    rounds.append(RefineRound(round=n, draft=draft))
                    return _stopped(rounds, judged, self.critic.name)
                verdict = Verdict.model_validate(judged.output)
                current = self._judge(n, draft, verdict)
            else:
                checked = self.critic(draft)
                found = await checked if inspect.isawaitable(checked) else checked
                problems = list(found)
                current = RefineRound(
                    round=n,
                    draft=draft,
                    notes=problems,
                    score=-float(len(problems)),
                    accepted=not problems,
                )
            rounds.append(current)
            if current.accepted:
                return RefineResult(
                    outcome=RefineOutcome.ACCEPTED, best=draft, best_round=n, rounds=rounds
                )
            previous, notes = text, current.notes
        return _finish(RefineOutcome.MAX_ROUNDS, rounds)

    def _judge(self, n: int, draft: Any, verdict: Verdict) -> RefineRound:
        assert self.rubric is not None
        given = verdict.by_criterion()
        judged = [given.get(name) for name in self.rubric.names]
        score = sum(s.score if s else 0 for s in judged) / len(judged)
        if self.accept is not None:
            accepted = self.accept(verdict)
        else:
            accepted = all(s is not None and s.passed for s in judged)
        failed = [f"{s.criterion}: {s.notes}" for s in judged if s and not s.passed and s.notes]
        return RefineRound(
            round=n,
            draft=draft,
            verdict=verdict,
            notes=[*verdict.revision_notes, *failed],
            score=score,
            accepted=accepted,
        )


# =========================================================================== helpers


def _with_round(context: RunContext | None, n: int) -> RunContext:
    ctx = context or RunContext()
    return replace(ctx, labels={**ctx.labels, ROUND_LABEL: str(n)})


def _as_text(draft: Any) -> str:
    return draft if isinstance(draft, str) else dumps_json(to_jsonable_python(draft))


def _writer_prompt(task: str, previous: str | None, notes: list[str]) -> str:
    if previous is None:
        return task
    feedback = "\n".join(f"- {n}" for n in notes) or "- (no specific notes: improve it overall)"
    return (
        f"{task}\n\nYour previous draft:\n<draft>\n{previous}\n</draft>\n\n"
        f"Revise it to address this feedback:\n{feedback}\n\n"
        "Return the complete revised draft."
    )


def _critic_prompt(task: str, rubric: Rubric, draft: str) -> str:
    return (
        f"The writer was given this task:\n{task}\n\n"
        f"Judge the draft against every criterion of this rubric:\n{rubric.render()}\n\n"
        f"Draft:\n<draft>\n{draft}\n</draft>"
    )


def _best(rounds: list[RefineRound]) -> RefineRound | None:
    judged = [r for r in rounds if r.score is not None]
    if judged:
        return max(judged, key=lambda r: (r.score, -r.round))
    return rounds[-1] if rounds else None


def _finish(
    outcome: RefineOutcome,
    rounds: list[RefineRound],
    stop: StopInfo | None = None,
    stopped_by: str | None = None,
) -> RefineResult:
    best = _best(rounds)
    return RefineResult(
        outcome=outcome,
        best=best.draft if best is not None else None,
        best_round=best.round if best is not None else None,
        rounds=rounds,
        stop=stop,
        stopped_by=stopped_by,
    )


def _stopped(rounds: list[RefineRound], result: AgentResult, agent: str) -> RefineResult:
    reason = result.stop_reason
    outcome = RefineOutcome.BUDGET if reason in _BUDGET_STOPS else RefineOutcome.FAILED
    return _finish(outcome, rounds, result.stop, agent)
