"""Agents: the hand-written model ⇄ tools loop on a LangGraph ``StateGraph``.

* :mod:`kit.agents.loop`: :class:`Agent` (definition), :class:`AgentApp` (compiled graph +
  ``run`` / ``stream`` / ``resume``), :class:`AgentResult`, :class:`StopReason`.
* :mod:`kit.agents.loop_detection`: repeated-call / cycle detection.
* :mod:`kit.agents.state`: the checkpointable graph state.
* :mod:`kit.agents.subagent`: agent-as-tool (:func:`subagent`), implementing the
  section below (answers to a child's pause are bound to it: :class:`SubagentPause`).
* :mod:`kit.agents.critic`: the evaluator–optimizer loop (:class:`WriterCritic`) with a
  rubric-scoring critic agent or a deterministic validator.

Handoff is a later work item.

What a ``subagent`` tool must do
--------------------------------
:meth:`Agent.run` inside a tool already gives context isolation, shared run labels, the
parent's budget scope (tokens / dollars count upward, turns stay local) and one event
tree. A ``subagent`` tool still has to add, because the loop alone cannot:

* **Answerable child pauses.** ``Agent.run()`` uses a throwaway in-memory thread, so a
  child's approval / question cannot be answered. The tool must run the child on the
  parent's *durable* checkpointer with a thread id derived from (parent thread, call id),
  be declared ``interrupts=True``, re-raise the child's pending interrupt payload with
  ``interrupt()`` and, when re-run with the answer, ``resume`` the child thread.
* **No repeated child spend after a parent crash.** Declare the tool's side-effect
  class as the most dangerous class among the child's tools (a ``read`` delegate is
  re-run after a crash; a side-effecting one gets an in-flight marker and is never
  re-run), and resume the child thread rather than starting a new one.
* **Condensed return.** Return the child's final text / structured output as the tool
  result, its items as the tool's items; the transcript stays in the child's thread.
"""

from kit.agents.critic import (
    Criterion,
    CriterionScore,
    RefineOutcome,
    RefineResult,
    RefineRound,
    Rubric,
    Validator,
    Verdict,
    WriterCritic,
)
from kit.agents.loop import (
    DEFAULT_BUDGET,
    DEFAULT_PROPAGATE,
    Agent,
    AgentApp,
    AgentResult,
    AgentStream,
    ApprovalAnswer,
    ApprovalAnswerItem,
    HistoryTransform,
    StopReason,
    ThreadBusyError,
)
from kit.agents.loop_detection import LoopDetection, LoopFinding
from kit.agents.state import AgentState
from kit.agents.subagent import (
    SubagentAnswer,
    SubagentPause,
    SubagentReport,
    subagent,
)

__all__ = [
    "DEFAULT_BUDGET",
    "DEFAULT_PROPAGATE",
    "Agent",
    "AgentApp",
    "AgentResult",
    "AgentState",
    "AgentStream",
    "ApprovalAnswer",
    "ApprovalAnswerItem",
    "Criterion",
    "CriterionScore",
    "HistoryTransform",
    "LoopDetection",
    "LoopFinding",
    "RefineOutcome",
    "RefineResult",
    "RefineRound",
    "Rubric",
    "StopReason",
    "SubagentAnswer",
    "SubagentPause",
    "SubagentReport",
    "ThreadBusyError",
    "Validator",
    "Verdict",
    "WriterCritic",
    "subagent",
]
