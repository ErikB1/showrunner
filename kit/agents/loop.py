"""The agent loop: a hand-written model ⇄ tools loop compiled into a LangGraph ``StateGraph``.

LangGraph supplies orchestration only (state, checkpoints, ``interrupt()``, streaming).
The nodes are plain async functions calling our :class:`~kit.llm.adapters.base.ChatModel`
and :class:`~kit.tools.ToolExecutor`; no LangChain models, ``ToolNode`` or prebuilt agents.

Graph
-----
::

    START → begin → model ⇄ tools
                     │  ↑↓    │
                     └──→ finalize → END        (model → model after a loop stop/nudge)

``begin``
    Starts an invocation: consumes the input messages, resets the per-run counters,
    answers tool calls a previous, dead invocation left dangling on the thread, emits
    ``RunStarted``.
``model``
    Checks the budget, builds the request (:meth:`AgentApp._build_request`), calls the
    model (:meth:`AgentApp._call_model`, ``complete()`` or ``stream()`` with deltas
    forwarded as events), appends the complete assistant message, classifies the answer
    (:meth:`AgentApp._classify`) and runs loop detection (:meth:`AgentApp._check_loop`).
``tools``
    Runs the turn's calls through the executor and appends ONE tool message answering
    all of them (see "Tool batches"). Re-enters itself to commit progress.
``finalize``
    Safety net (repairs anything that would not validate), emits ``RunFinished``.

The ``model`` and ``tools`` nodes route only through ``Command(goto=...)`` and have no
static out-edge, so a re-entered tools node can never run in parallel with the model.

A turn never ends on unanswered tool calls
------------------------------------------
Every way a run stops leaves a history that passes ``Request.validate_conversation()``
and can be continued by the next run on the same thread:

===========================  ==============================================================
stop                         what happens to the last turn's tool calls
===========================  ==============================================================
``completed``                no pending calls (the model answered without calls)
``max_turns`` /              checked before each model call (the last message is then a
``budget_*``                 tool result or the user's message) and before each tool
                             batch: calls not yet run are answered ``is_error``
                             "not executed: <reason>"; calls already finished keep their
                             real results
``budget_time`` (deadline)   the model call / tool batch in flight is cancelled at the
                             deadline; finished calls keep real results, a side-effecting
                             call cut mid-flight gets "may or may not have executed",
                             the rest "not executed"
``loop_detected``            stop (``on_detect="stop"``, or detected again after
                             ``max_nudges``): **all** calls of the turn are answered
                             "not executed: loop". A nudge (before that) answers only
                             the looping calls with the nudge text; the turn's other
                             calls run normally
``max_tokens`` with calls    ``on_max_tokens="continue"`` (default): complete calls run,
                             calls with truncated / invalid JSON arguments get the
                             executor's "arguments were not valid JSON, not run" error,
                             and the loop continues; after ``max_consecutive_truncations``
                             such responses in a row, or with ``"stop"``: all calls
                             answered "not executed" (truncated ones with the repair
                             module's "arguments incomplete" text), stop ``max_tokens``
``max_tokens`` without calls stop ``max_tokens``; the truncated text is the final text
``refusal`` / content filter calls (if any) answered "not executed"; stop ``refusal``
``context_length``           as refusal (a later compaction step will react instead)
``model_error`` (LLMError    nothing was appended (the error happened before an answer);
after the reliability layer) the history ends with a tool result or user message
``invalid_output``           structured output failed after the adapter's repair retry:
                             the bad answer is appended (text only), stop
error that propagates        bugs: ``AdapterError``, ``BadRequestError`` (but not
                             ``ContextLengthError``), ``UnsupportedCapability``, and
                             anything that is not an ``LLMError`` (``propagate_errors=``).
                             The step writes nothing (a ``RunFailed`` event is emitted);
                             the thread keeps its last checkpoint, which validates; a new
                             run on the thread starts from ``begin``
cancellation / process kill  the step in flight writes nothing. Resuming the thread re-runs
                             it (side-effecting calls are protected by the in-flight
                             markers below); a *new* run on the thread instead answers the
                             dangling calls in ``begin``: real results for calls that
                             finished, "may or may not have executed" for side-effecting
                             calls that were running, "not executed" for side-effecting
                             calls that never started, "safe to call again" for reads
===========================  ==============================================================

Events on a stop path: every call the loop answers itself gets one ``ToolCallFinished``
(outcome ``not_executed`` / ``lost``), always inside its batch: a ``ToolBatchStarted``
for that turn precedes it (emitted then if the batch had not started), so a tracer or
trajectory eval can group the calls by batch. Budget stops add ``BudgetTripped``, loop
stops ``LoopDetected``; every stop ends with ``RunFinished``.

Tool batches: approval, pauses, durability
------------------------------------------
The tools node delegates to :class:`kit.tools.ToolStep` (``kit/tools/step.py``, the one
implementation of a tool batch inside a graph node; its docstring has the full protocol
and guarantee table) and adds the budget check, the time-budget deadline around each
segment and the events. In short:

* **Approval**, once, up front, for the whole batch, before anything runs: one
  ``interrupt({"type": "tool_approval", "requests": [...]})`` whose answer is validated
  inside ``interrupt()`` (an invalid one is rejected and not recorded; a bare boolean or
  an approval without the request's ``idempotency_key`` is invalid), or one call of the
  executor's ``approver=`` callback. Resume with :meth:`AgentResult.approve_all`,
  ``ApprovalRequest.approve()``, or the request echoed with ``"approved": true``.
  :meth:`AgentApp.resume` converts the value to JSON and addresses the pending interrupt
  by id (a dict answer is never mistaken for LangGraph's ``{interrupt_id: value}`` map).
* **Segments with in-flight markers**: side-effecting calls are at most once across a
  kill (``durability="sync"``, enforced for agents with side-effecting tools); reads
  are re-run. A side-effecting tool that also pauses is at-least-once for its effect
  after ``interrupt()`` (see ``kit.tools.step``).
* **One runner per thread**: a second ``run`` / ``resume`` on a thread that is active in
  this process raises :class:`ThreadBusyError`; across processes the checkpointer's run
  lease does the same (``kit.runtime.thread_lease``: a Postgres advisory lock held for
  the run).
* **Items** (``ToolOutput.items``, JSON) are collected into the state and the
  ``ToolCallFinished`` events; they never enter model context.

Errors
------
An ``LLMError`` that reaches the loop has been through the reliability layer (retry /
fallback wrappers are ``ChatModel`` s too). It ends the run with a typed stop
(``model_error``, ``context_length``, ``refusal``, ``max_tokens``, ``invalid_output``)
and the error attached (``StopInfo.error`` in the state, the exception object on
:attr:`AgentResult.error` in the process that saw it); the bug classes above propagate.
``UnusableAnswerError`` s raised for structured output (refusal / truncation /
pause) carry the response; the loop treats it like an ordinary answer with that stop
reason.

Budget and usage
----------------
The agent's budget scope (``Agent.budget``, default :data:`DEFAULT_BUDGET`: 25 turns and
one hour of running time) counts its
own turns only (a sub-agent's turns never use up the parent's ``max_turns``); tokens and
dollars of sub-agents propagate up. With ``ledger=`` the scope's tokens and dollars come
from the ledger's entries for this invocation (``invocation_id`` label: everything the
ledger saw, partial and repair calls included, and never a sibling's spend); without a
ledger they are the accepted responses' tokens plus partial usage seen on a broken
stream, and a dollar ceiling is impossible. ``max_output_tokens`` is clamped to the
tokens left. A ledger that was not restored after a restart makes the resume fail with
``BudgetMeterError`` instead of silently granting a new budget.

Structured output
-----------------
``output_schema`` is sent on every request (one stable request shape: cache-friendly).
Tool-use turns are returned unvalidated by the adapter; the final answer is validated
(with the adapter's one repair retry) and its parsed value stored as JSON in
``agent_output``; :attr:`AgentResult.output` re-validates it into the Pydantic model when
one was given.

Nesting (agent-as-tool) and embedding
-------------------------------------
:meth:`Agent.run` / :meth:`AgentApp.run` can be awaited inside another agent's tool: the
nested run gets its own thread and checkpointer (isolated context; its interrupts come
back as an interrupted :class:`AgentResult` instead of pausing the parent), inherits the
parent's run labels, budget scope and event forwarding (see ``kit.runtime.context``).
It may share the parent's tool executor: the executor detects the re-entry and runs the
nested batch under its caller's slot. What a ``subagent`` tool must add is in the
``kit.agents`` package docstring. :attr:`AgentApp.graph` is the compiled graph for
embedding as a subgraph node (input: :meth:`AgentApp.graph_input`; its channels are
prefixed ``agent_`` so they do not collide with the parent's).

Context management
------------------
``context_policy=`` (:class:`kit.context.ContextPolicy`, off by default): before each
model call the request's tokens are counted (``ModelCallStarted.input_tokens_estimate``;
the estimate is corrected from the input tokens each response reports); past the
policy's threshold of the input budget old tool results are cleared, then older turns are
compacted into a summary by one model call (``ContextCleared`` / ``ContextCompacted``
events; ledger label ``call_purpose=context_compaction``). The edits live in the
``agent_context`` channel, never in the stored history, and are committed before the
turn's call (the model node re-enters itself), so a kill after the compaction is committed
does not repeat or re-pay it (a kill between the summary call's answer and that commit
re-pays the summary, as for any model call). Details and guarantees: ``kit/context/policy.py``.
``artifact_resolver=`` / ``artifact_offloader=``: images by reference
(``kit.messages.refs``); an expired reference becomes a placeholder in the model view.

Not covered here: a final "summarise" call when a ceiling is hit.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import inspect
import logging
import threading
from collections import OrderedDict
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import aclosing, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.config import get_stream_writer
from langgraph.errors import GraphBubbleUp, is_invalid_resume
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Command, Interrupt
from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from kit.agents.loop_detection import (
    LoopDetection,
    LoopFinding,
    Observation,
    detect,
    result_hash,
)
from kit.agents.state import AgentState, LoopState
from kit.context import (
    COMPACTION_PURPOSE,
    MAX_SUMMARY_FAILURES,
    MIN_RESULT_CHARS,
    RESULT_CHARS,
    ContextPolicy,
    ContextState,
    apply_context,
    calibrated,
    clearable,
    compactable,
    observed_ratio,
    render_transcript,
    summary_request_text,
)
from kit.llm.adapters.base import ChatModel
from kit.llm.clock import SYSTEM_CLOCK, Clock
from kit.llm.errors import (
    AdapterError,
    BadRequestError,
    ContextLengthError,
    LLMError,
    SchemaValidationError,
    UnsupportedCapability,
    UnusableAnswerError,
)
from kit.llm.ledger import Ledger
from kit.llm.streaming import (
    BlockStart,
    MessageEnd,
    ReasoningDelta,
    StreamRestart,
    TextDelta,
    ToolCallArgsDelta,
    UsageUpdate,
)
from kit.llm.types import (
    CacheHints,
    Effort,
    Message,
    OutputSchema,
    Request,
    Response,
    Role,
    TextBlock,
    ToolCallBlock,
    Usage,
    drop_empty_text,
)
from kit.llm.types import (
    StopReason as ModelStopReason,
)
from kit.messages import (
    ArtifactOffloader,
    ArtifactResolver,
    StoredMessage,
    repair_tool_calls,
    to_model,
    to_stored,
)
from kit.runtime.budgets import (
    Budget,
    BudgetKind,
    BudgetScope,
    BudgetSnapshot,
    BudgetTrip,
    BudgetUsage,
    UsageMeter,
    ledger_usage_meter,
    require_invocation_index,
)
from kit.runtime.checkpoint import ThreadBusyError, thread_lease
from kit.runtime.context import (
    ParentLink,
    RunContext,
    RunInfo,
    current_parent,
    new_id,
    parent_scope,
)
from kit.runtime.events import (
    ApprovalDecided,
    ApprovalRequested,
    BudgetTripped,
    ContextCleared,
    ContextCompacted,
    ErrorInfo,
    Event,
    EventEmitter,
    EventSink,
    LoopDetected,
    ModelCallFinished,
    ModelCallStarted,
    ModelDelta,
    ModelStreamRestarted,
    RepairApplied,
    RunFailed,
    RunFinished,
    RunPaused,
    RunStarted,
    StopInfo,
    ToolBatchStarted,
    ToolCallFinished,
    ToolCallRef,
    ToolCallStarted,
)
from kit.tools import (
    APPROVAL_INTERRUPT_TYPE,
    ApprovalDecision,
    ApprovalRequest,
    SideEffect,
    StepObserver,
    StepRuntime,
    ToolBatch,
    ToolCallStart,
    ToolExecution,
    ToolExecutor,
    ToolOutcome,
    Toolset,
    ToolStep,
    ToolStepState,
)
from kit.tools.step import ApprovalAnswer, ApprovalAnswerItem

__all__ = [
    "DEFAULT_BUDGET",
    "DEFAULT_PROPAGATE",
    "Agent",
    "AgentApp",
    "AgentResult",
    "AgentStream",
    "ApprovalAnswer",
    "ApprovalAnswerItem",
    "HistoryTransform",
    "StopReason",
    "ThreadBusyError",
]

log = logging.getLogger("kit.agents")


class StopReason(StrEnum):
    """Why an agent run stopped (``AgentResult.stop.reason``)."""

    COMPLETED = "completed"
    MAX_TURNS = "max_turns"
    BUDGET_TOKENS = "budget_tokens"
    BUDGET_DOLLARS = "budget_dollars"
    BUDGET_TIME = "budget_time"
    LOOP_DETECTED = "loop_detected"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"
    CONTEXT_LENGTH = "context_length"
    INVALID_OUTPUT = "invalid_output"
    MODEL_ERROR = "model_error"


_TRIP_REASON = {
    BudgetKind.TURNS: StopReason.MAX_TURNS,
    BudgetKind.TOKENS: StopReason.BUDGET_TOKENS,
    BudgetKind.DOLLARS: StopReason.BUDGET_DOLLARS,
    BudgetKind.TIME: StopReason.BUDGET_TIME,
}

#: LLM errors that are bugs / misconfiguration and propagate out of the run instead of
#: becoming a typed stop. ``ContextLengthError`` (a ``BadRequestError``) never propagates.
DEFAULT_PROPAGATE: tuple[type[LLMError], ...] = (
    AdapterError,
    BadRequestError,
    UnsupportedCapability,
)

DEFAULT_BUDGET = Budget(max_turns=25, max_seconds=3600)
"""The budget of an :class:`Agent` that is given none: 25 model turns and one hour of
running time (paused time at an interrupt, and a callback approver's wait, do not
count; bound the latter with ``Agent(approval_timeout_s=...)``). The time ceiling makes sure
a run cannot hang forever, e.g. a model call on the last model of a route waiting
through repeated rate-limit pauses with no deadline of its own: at the ceiling the call
is cancelled and the run stops with ``budget_time``. To disable a ceiling, pass your own
budget without it (``Budget(max_turns=25)`` has no time limit; ``Budget()`` none at
all)."""

HistoryTransform = Callable[[list[Message]], list[Message] | Awaitable[list[Message]]]
"""Seam applied to the model view of the history before every call (compaction, tool
result clearing). Must return a valid conversation; must not mutate its input."""


_MISSING: Any = object()
_ERRORS_KEPT = 128


# =========================================================================== results


@dataclass
class AgentResult:
    """What a run (or a pause) left behind."""

    thread_id: str
    invocation_id: str
    run_id: str
    stop: StopInfo | None
    """None while the run is paused (``interrupted``)."""
    text: str
    """Text of the last assistant message."""
    output: Any
    """Structured output (Pydantic instance if the schema had a model, else JSON)."""
    messages: list[StoredMessage]
    usage: Usage
    """Summed usage of the accepted model responses of this invocation."""
    turns: int
    items: list[Any]
    interrupts: list[Any] = field(default_factory=list)
    """Values of pending interrupts (approval payloads, or a tool's own payload)."""
    elapsed_s: float = 0.0
    budget: BudgetSnapshot | None = None
    """The agent scope's budget state (turns, tokens and dollars incl. sub-agents)."""
    error: BaseException | None = None
    """The ``LLMError`` that ended the run (only in the process that saw it)."""

    @property
    def stop_reason(self) -> StopReason | None:
        return StopReason(self.stop.reason) if self.stop is not None else None

    @property
    def completed(self) -> bool:
        return self.stop_reason is StopReason.COMPLETED

    @property
    def interrupted(self) -> bool:
        return bool(self.interrupts)

    @property
    def transcript(self) -> list[Message]:
        """The conversation as canonical messages (model view)."""
        return to_model(self.messages)

    @property
    def approval_requests(self) -> list[ApprovalRequest]:
        out: list[ApprovalRequest] = []
        for value in self.interrupts:
            if isinstance(value, dict) and value.get("type") == APPROVAL_INTERRUPT_TYPE:
                out.extend(ApprovalRequest.model_validate(r) for r in value["requests"])
        return out

    def approve_all(self, reason: str | None = None) -> dict[str, ApprovalDecision]:
        """Decisions approving every pending request (bound to their arguments)."""
        self._no_subagent_pause()
        return {r.call_id: r.approve(reason) for r in self.approval_requests}

    def deny_all(self, reason: str | None = None) -> dict[str, ApprovalDecision]:
        self._no_subagent_pause()
        return {r.call_id: r.deny(reason) for r in self.approval_requests}

    def _no_subagent_pause(self) -> None:
        """A sub-agent's pause is answered through ``SubagentPause``: an approval map built
        here would be ``{}`` and the pause silently asked again. (The type is compared as
        a string: ``kit.agents.subagent`` imports this module.)"""
        if any(isinstance(v, dict) and v.get("type") == "subagent_pause" for v in self.interrupts):
            raise ValueError(
                "a sub-agent is waiting: answer with "
                "kit.agents.SubagentPause.model_validate(result.interrupts[0]).approve_all() "
                "(or .deny_all() / .answer(value)), not AgentResult.approve_all()"
            )


# =========================================================================== the agent


class Agent:
    """An agent definition. :meth:`compile` turns it into a runnable :class:`AgentApp`."""

    def __init__(
        self,
        *,
        name: str,
        model: ChatModel,
        system: str | None = None,
        tools: Toolset | None = None,
        executor: ToolExecutor | None = None,
        output_schema: type[BaseModel] | OutputSchema | dict[str, Any] | None = None,
        effort: Effort | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        parallel_tool_calls: bool | None = None,
        cache_hints: CacheHints | None = None,
        budget: Budget | None = None,
        loop_detection: LoopDetection | None = None,
        streaming: bool = False,
        on_max_tokens: Literal["continue", "stop"] = "continue",
        max_consecutive_truncations: int = 2,
        history_transform: HistoryTransform | None = None,
        context_policy: ContextPolicy | None = None,
        artifact_resolver: ArtifactResolver | None = None,
        artifact_offloader: ArtifactOffloader | None = None,
        ledger: Ledger | None = None,
        usage_meter: Callable[[RunInfo], UsageMeter] | None = None,
        approval_timeout_s: float | None = None,
        clock: Clock | None = None,
        now: Callable[[], datetime] | None = None,
        sinks: Sequence[EventSink] = (),
        propagate_errors: tuple[type[BaseException], ...] = DEFAULT_PROPAGATE,
    ) -> None:
        if executor is not None and tools is not None and executor.toolset is not tools:
            raise ValueError("executor must be bound to the agent's toolset")
        self.name = name
        self.model = model
        self.system = system
        self.tools = executor.toolset if executor is not None else (tools or Toolset())
        self.executor = executor or ToolExecutor(self.tools)
        self.output_schema: OutputSchema | None = (
            None
            if output_schema is None
            else output_schema
            if isinstance(output_schema, OutputSchema)
            else OutputSchema.model_validate(output_schema)
        )
        self.effort: Effort | None = effort
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.parallel_tool_calls = parallel_tool_calls
        self.cache_hints = cache_hints
        self.budget = budget if budget is not None else DEFAULT_BUDGET
        self.loop_detection = loop_detection or LoopDetection()
        self.streaming = streaming
        if max_consecutive_truncations < 1:
            raise ValueError("max_consecutive_truncations must be >= 1")
        self.on_max_tokens = on_max_tokens
        self.max_consecutive_truncations = max_consecutive_truncations
        self.history_transform = history_transform
        self.context_policy = context_policy
        """Token counting, tool-result clearing and compaction (``kit.context``); None:
        off (the history is sent as it is)."""
        self.artifact_resolver = artifact_resolver
        """Loads a referenced image into the model view (None: a placeholder is shown).
        An expired reference is never resolved (``kit.messages.refs``)."""
        self.artifact_offloader = artifact_offloader
        """Stores inline images of new messages (input, tool results) and keeps a
        reference in the stored history instead (None: images stay inline)."""
        if self.budget.max_dollars is not None and ledger is None and usage_meter is None:
            raise ValueError("a dollar budget needs ledger= or usage_meter=")
        if ledger is not None and usage_meter is None:
            require_invocation_index(ledger)  # fail here, not on the first model call
        self.ledger = ledger
        self.usage_meter = usage_meter
        if approval_timeout_s is not None and approval_timeout_s <= 0:
            raise ValueError("approval_timeout_s must be positive")
        self.approval_timeout_s = approval_timeout_s
        """Bound on a callback approver's wait (None: it may wait indefinitely); the
        requests are denied when it expires. The wait never counts as running time."""
        self.clock: Clock = clock or SYSTEM_CLOCK
        self.now: Callable[[], datetime] = now or (lambda: datetime.now(UTC))
        self.sinks = tuple(sinks)
        self.propagate_errors = propagate_errors
        # Frozen, cache-stable request prefix: computed once.
        self.tool_specs = self.tools.specs()

    def __repr__(self) -> str:
        return f"Agent({self.name!r}, model={self.model.model!r}, tools={list(self.tools.names)})"

    def usage_source(self, info: RunInfo) -> tuple[UsageMeter | None, bool]:
        """Where the agent scope's tokens / dollars come from (None: accepted responses),
        and whether that source covers sub-agents (a root agent reading the ledger by
        ``root_invocation_id``)."""
        if self.usage_meter is not None:
            return self.usage_meter(info), False
        if self.ledger is not None:
            root = info.depth == 0
            meter = ledger_usage_meter(self.ledger, invocation_id=info.invocation_id, subtree=root)
            return meter, root
        return None, False

    @property
    def has_side_effects(self) -> bool:
        return any(t.policy.side_effect is not SideEffect.READ for t in self.tools)

    def compile(
        self,
        checkpointer: Any = None,
        *,
        interrupt_before: Sequence[str] | None = None,
        interrupt_after: Sequence[str] | None = None,
        durability: Literal["sync", "async", "exit"] = "sync",
        recursion_limit: int = 10_000,
    ) -> AgentApp:
        """A runnable app. ``checkpointer=None`` → a fresh ``InMemorySaver``."""
        return AgentApp(
            self,
            checkpointer if checkpointer is not None else InMemorySaver(),
            interrupt_before=interrupt_before,
            interrupt_after=interrupt_after,
            durability=durability,
            recursion_limit=recursion_limit,
        )

    async def run(
        self,
        input: str | Message | Sequence[Message],  # noqa: A002
        *,
        context: RunContext | None = None,
    ) -> AgentResult:
        """Run once on a fresh in-memory thread (e.g. inside another agent's tool)."""
        return await self.compile().run(input, context=context)


# =========================================================================== app


@dataclass
class _Live:
    """Process-local objects of a run (LangGraph runtime context; never checkpointed)."""

    sinks: tuple[EventSink, ...] = ()
    budget_parent: BudgetScope | None = None
    forward: Callable[[Event], None] | None = None


@dataclass(frozen=True)
class _Resume:
    value: Any


class _DeadlineExceeded(Exception):
    pass


_BUSY: set[tuple[int, str]] = set()
_BUSY_LOCK = threading.Lock()  # one registry for every event loop / thread of the process
"""(checkpointer id, thread id) of the threads with an active run in this process."""


@dataclass
class _Spent:
    """Usage seen on a stream that did not complete (charged when there is no ledger)."""

    usage: Usage = field(default_factory=Usage)


class AgentApp:
    """A compiled agent: the LangGraph graph plus run / stream / resume entry points."""

    def __init__(
        self,
        agent: Agent,
        checkpointer: Any,
        *,
        interrupt_before: Sequence[str] | None = None,
        interrupt_after: Sequence[str] | None = None,
        durability: Literal["sync", "async", "exit"] = "sync",
        recursion_limit: int = 10_000,
    ) -> None:
        if durability != "sync" and agent.has_side_effects:
            raise ValueError(
                f"durability={durability!r} would void the at-most-once guarantee for the "
                "side-effecting tools of agent "
                f"{agent.name!r} (the in-flight marker must be stored before the call "
                "runs); use durability='sync', or a read-only toolset"
            )
        self.agent = agent
        self.durability: Literal["sync", "async", "exit"] = durability
        self.recursion_limit = recursion_limit
        self._step_runtime = StepRuntime()
        self._errors: OrderedDict[str, BaseException] = OrderedDict()
        self.graph = self.builder().compile(
            checkpointer=checkpointer,
            interrupt_before=list(interrupt_before) if interrupt_before else None,
            interrupt_after=list(interrupt_after) if interrupt_after else None,
            name=agent.name,
        )

    def builder(self) -> StateGraph[Any, Any, Any, Any]:
        """The uncompiled graph (to compile with other options or embed)."""
        g: StateGraph[Any, Any, Any, Any] = StateGraph(AgentState, context_schema=_Live)
        g.add_node("begin", self._guarded(self._begin))
        g.add_node("model", self._guarded(self._model), destinations=("tools", "model", "finalize"))
        g.add_node("tools", self._guarded(self._tools), destinations=("tools", "model", "finalize"))
        g.add_node("finalize", self._guarded(self._finalize))
        g.add_edge(START, "begin")
        g.add_edge("begin", "model")
        g.add_edge("finalize", END)
        return g

    # ------------------------------------------------------------------ public API

    def graph_input(
        self,
        input: str | Message | Sequence[Message],  # noqa: A002
        *,
        info: RunInfo | None = None,
    ) -> dict[str, Any]:
        """Graph input for a new invocation (for embedding the graph as a subgraph)."""
        messages = _as_messages(input)
        out: dict[str, Any] = {"agent_inbox": [m.model_dump(mode="json") for m in messages]}
        if info is not None:
            out["agent_start"] = info.model_dump(mode="json")
        return out

    async def run(
        self,
        input: str | Message | Sequence[Message],  # noqa: A002
        *,
        thread_id: str | None = None,
        context: RunContext | None = None,
    ) -> AgentResult:
        """Run a new invocation to completion (or to a pause)."""
        stream = self.stream(input, thread_id=thread_id, context=context, _events=False)
        async for _ in stream:
            pass
        assert stream.result is not None
        return stream.result

    def stream(
        self,
        input: str | Message | Sequence[Message],  # noqa: A002
        *,
        thread_id: str | None = None,
        context: RunContext | None = None,
        include_deltas: bool = True,
        _events: bool = True,
    ) -> AgentStream:
        """Iterate the run's typed events; ``.result`` is set when iteration ends."""
        tid = thread_id or new_id("thread-")
        live, parent = self._live_for(context)
        info = RunInfo.create(agent=self.agent.name, context=context, parent=parent)
        payload = self.graph_input(input, info=info)
        return AgentStream(self, payload, tid, live, include_deltas=include_deltas, events=_events)

    async def resume(
        self,
        thread_id: str,
        value: Any = _MISSING,
        *,
        context: RunContext | None = None,
    ) -> AgentResult:
        """Continue a paused or crashed thread. ``value`` answers the pending interrupt
        (approval decisions or the tool's answer; converted to JSON first); without it
        the thread simply continues from its last checkpoint (after a process kill or a
        static breakpoint)."""
        stream = self.resume_stream(thread_id, value, context=context, _events=False)
        async for _ in stream:
            pass
        assert stream.result is not None
        return stream.result

    def resume_stream(
        self,
        thread_id: str,
        value: Any = _MISSING,
        *,
        context: RunContext | None = None,
        include_deltas: bool = True,
        _events: bool = True,
    ) -> AgentStream:
        live, _ = self._live_for(context)
        payload = None if value is _MISSING else _Resume(to_jsonable_python(value))
        return AgentStream(
            self, payload, thread_id, live, include_deltas=include_deltas, events=_events
        )

    async def result(self, thread_id: str) -> AgentResult:
        """The thread's current state as an :class:`AgentResult`."""
        snapshot = await self.graph.aget_state(self._config(thread_id))
        values: dict[str, Any] = dict(snapshot.values or {})
        interrupts = [i.value for i in snapshot.interrupts]
        return self._result(thread_id, values, interrupts)

    # ------------------------------------------------------------------ internals

    def _config(self, thread_id: str) -> Any:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": self.recursion_limit}

    def _live_for(self, context: RunContext | None) -> tuple[_Live, ParentLink | None]:
        ctx = context or RunContext()
        parent = ctx.parent or (current_parent() if ctx.inherit_parent else None)
        live = _Live(
            sinks=(*self.agent.sinks, *ctx.sinks),
            budget_parent=ctx.budget_parent or (parent.budget if parent else None),
            forward=parent.forward if parent else None,
        )
        return live, parent

    def _result(
        self, thread_id: str, values: Mapping[str, Any], interrupts: list[Any]
    ) -> AgentResult:
        stored = [StoredMessage.model_validate(m) for m in values.get("agent_messages") or []]
        info = values.get("agent_run") or {}
        inv = info.get("invocation_id", "")
        stop = StopInfo.model_validate(values["agent_stop"]) if values.get("agent_stop") else None
        last = next((m for m in reversed(stored) if m.role is Role.ASSISTANT), None)
        output = values.get("agent_output")
        schema = self.agent.output_schema
        if output is not None and schema is not None and schema.model is not None:
            output = schema.model.model_validate(output)
        budget = BudgetSnapshot.model_validate(values.get("agent_budget") or {})
        return AgentResult(
            thread_id=thread_id,
            invocation_id=inv,
            run_id=info.get("run_id", ""),
            stop=None if interrupts else stop,
            text=to_model([last])[0].text if last is not None else "",
            output=output,
            messages=stored,
            usage=Usage.model_validate(values.get("agent_usage") or {}),
            turns=values.get("agent_turns", 0),
            items=list(values.get("agent_items") or []),
            interrupts=interrupts,
            elapsed_s=budget.usage.seconds,
            budget=budget,
            error=self._errors.pop(inv, None),
        )

    def _live(self, runtime: Runtime[Any] | None) -> _Live:
        ctx = getattr(runtime, "context", None)
        return ctx if isinstance(ctx, _Live) else _Live(sinks=self.agent.sinks)

    def _remember_error(self, invocation_id: str, err: BaseException) -> None:
        self._errors[invocation_id] = err
        while len(self._errors) > _ERRORS_KEPT:  # never popped when used as a subgraph
            self._errors.popitem(last=False)

    def _guarded(self, node: Callable[[AgentState, Runtime[_Live]], Awaitable[Any]]) -> Any:
        """Emit ``RunFailed`` when an exception propagates out of a step (not for pauses,
        cancellation or a rejected resume value)."""

        @functools.wraps(node)
        async def guarded(state: AgentState, runtime: Runtime[_Live]) -> Any:
            try:
                return await node(state, runtime)
            except GraphBubbleUp:
                raise
            except Exception as exc:
                if not is_invalid_resume(exc):
                    self._emit_failed(state, runtime, exc)
                raise

        return guarded

    def _emit_failed(self, state: AgentState, runtime: Runtime[_Live], exc: Exception) -> None:
        raw = state.get("agent_start") or state.get("agent_run")
        if not raw:
            return
        try:
            info = RunInfo.model_validate(raw)
            live = self._live(runtime)
            emitter = EventEmitter(
                envelope=info.envelope(),
                seq=0 if state.get("agent_start") else state.get("agent_event_seq", 0),
                sinks=live.sinks,
                writer=get_stream_writer(),
                forward=live.forward,
                now=self.agent.now,
            )
            emitter.notify(
                RunFailed,
                span_id=info.span_id,
                parent_span_id=info.parent_span_id,
                error=ErrorInfo.of(exc),
            )
        except Exception:
            log.exception("could not emit RunFailed")  # must not replace the real error

    # ------------------------------------------------------------------ node: begin

    async def _begin(self, state: AgentState, runtime: Runtime[_Live]) -> dict[str, Any]:
        agent = self.agent
        live = self._live(runtime)
        start = state.get("agent_start")
        if start:
            info = RunInfo.model_validate(start)
        else:  # graph used directly (subgraph embedding): a new invocation
            info = RunInfo.create(agent=agent.name, context=None, parent=current_parent())
        step = _Step(self, info, live, budget=None, seq=0)
        stored = _load(state)
        continued = bool(stored)
        new: list[dict[str, Any]] = []

        # A previous invocation on this thread may have died with calls unanswered.
        last = stored[-1] if stored else None
        if last is not None and last.role is Role.ASSISTANT and _tool_calls(last):
            new.append(_dump(self._close_dangling(step, last, state.get("agent_batch"))))

        inbox = [Message.model_validate(m) for m in state.get("agent_inbox") or []]
        for i, m in enumerate(inbox):
            new.append(_dump(self._stored(m, f"{info.invocation_id}:in:{i}", info)))
        if not inbox and (last is None or last.role is not Role.USER):
            raise ValueError("an agent run needs input: pass at least one user message")

        step.events.emit(
            RunStarted,
            span_id=info.span_id,
            parent_span_id=info.parent_span_id,
            provider=agent.model.provider,
            model=agent.model.model,
            continued_thread=continued,
            input_messages=len(inbox),
            budget=agent.budget.model_dump(mode="json"),
        )
        return step.commit(
            agent_inbox=[],
            agent_start=None,
            agent_run=info.model_dump(mode="json"),
            agent_messages=new,
            agent_turns=0,
            agent_usage=Usage().model_dump(mode="json"),
            agent_batch=None,
            agent_loop=LoopState().model_dump(mode="json"),
            agent_truncations=0,
            agent_items=[],
            agent_stop=None,
            agent_output=None,
        )

    def _close_dangling(self, step: _Step, last: StoredMessage, saved: Any) -> StoredMessage:
        """Answer the calls of an assistant turn a dead invocation left unanswered: real
        results for finished calls, "may or may not have executed" for calls that may
        have run (marked side-effecting calls, and reads), "not executed" for the rest
        (side-effecting calls without a marker never started)."""
        calls = _tool_calls(last)
        ts = self._tool_step(step, 0, calls, saved, last.id)
        kept = ts.state.done_ids()
        batch = ts.stop("the run was abandoned", maybe_running=[c.id for c in calls])
        assert batch.message is not None
        step.events.emit(
            RepairApplied,
            span_id=step.info.span_id,
            parent_span_id=step.info.parent_span_id,
            reason="a previous run on this thread stopped with unanswered tool calls",
            actions=[
                {
                    "kind": "kept_result" if c.id in kept else "synthesized_result",
                    "tool_call_id": c.id,
                }
                for c in calls
            ],
        )
        return self._stored(batch.message, f"{last.id}:closed", step.info)

    # ------------------------------------------------------------------ node: model

    async def _model(self, state: AgentState, runtime: Runtime[_Live]) -> Command[Any]:
        step = _Step.from_state(self, state, self._live(runtime))
        info = step.info
        turn = state.get("agent_turns", 0) + 1

        trip = step.scope.check()
        if trip is not None:
            step.events.emit(
                BudgetTripped,
                span_id=info.span_id,
                parent_span_id=info.parent_span_id,
                trip=trip,
                where="before_model",
            )
            return self._stop(step, _trip_stop(trip, turn - 1))

        policy = self.agent.context_policy
        ctx = _context(state)
        raw = estimate = None
        try:  # the history transform and a compaction (a model call itself) are run time too
            request = await _with_deadline(self._build_request(state, step, ctx), step.scope)
            if policy is not None:
                raw = policy.counter.count(request)
                estimate = calibrated(raw, ctx.ratio)
                budget, trigger, goal = self._limits(policy, request)
                if estimate > trigger:
                    edited = await _with_deadline(
                        self._edit_context(
                            step, state, turn, ctx, estimate, (budget, trigger, goal)
                        ),
                        step.scope,
                    )
                    if edited is not None:
                        return edited
        except _DeadlineExceeded:
            return self._deadline_stop(step, turn - 1)
        outcome = await self._call_model(step, state, request, turn, estimate)
        if isinstance(outcome, Command):
            return outcome
        response, error = outcome

        usage = Usage.model_validate(state.get("agent_usage") or {}) + response.usage
        step.charge_response(response.usage)
        message = drop_empty_text(response.message)
        calls = message.tool_calls
        new: list[dict[str, Any]] = []
        assistant_id = f"{info.invocation_id}:{turn}:assistant"
        if message.content:
            new.append(_dump(self._stored(message, assistant_id, info, response.request_id)))
        base: dict[str, Any] = {
            "agent_turns": turn,
            "agent_usage": usage.model_dump(mode="json"),
            "agent_messages": new,
        }
        ratio = observed_ratio(raw, response.usage.total_input_tokens) if raw else None
        if ratio is not None:
            base["agent_context"] = ctx.model_copy(update={"ratio": ratio}).model_dump(mode="json")

        stop = self._classify(state, response, error, turn, base)
        if stop is not None:
            if calls:
                reason = (
                    "a repeated-call loop was detected"
                    if stop.reason == StopReason.LOOP_DETECTED
                    else f"the response stopped ({response.stop_reason.value}) before it ran"
                )
                base["agent_messages"] = [*new, self._answer_unexecuted(step, turn, calls, reason)]
            return self._stop(step, stop, **base)

        nudged = self._check_loop(step, state, turn, calls, base)
        if isinstance(nudged, StopInfo):
            reason = "a repeated-call loop was detected"
            base["agent_messages"] = [*new, self._answer_unexecuted(step, turn, calls, reason)]
            return self._stop(step, nudged, **base)
        if nudged is not None:
            base["agent_batch"] = nudged.model_dump(mode="json")
        return Command(update=step.commit(**base), goto="tools")

    async def _build_request(
        self, state: AgentState, step: _Step, ctx: ContextState | None = None
    ) -> Request:
        """The request: frozen system prompt and tool list (the cache-stable prefix), the
        model view of the history (context edits applied, artifact references resolved,
        expired ones as placeholders) after the ``history_transform`` seam, request
        options, ``max_output_tokens`` clamped to the tokens left, ledger labels."""
        agent = self.agent
        stored = _load(state)
        if ctx is not None:
            stored = apply_context(stored, ctx)
        history = to_model(stored, resolver=agent.artifact_resolver, now=agent.now())
        if agent.history_transform is not None:
            transformed = agent.history_transform(history)
            history = await transformed if inspect.isawaitable(transformed) else transformed
        max_out = agent.max_output_tokens
        left = step.scope.remaining_tokens()
        if left is not None:
            caps = agent.model.capabilities
            default = min(caps.default_max_output_tokens, caps.max_output_tokens)
            max_out = max(1, min(max_out or default, left))
        return Request(
            messages=history,
            system=agent.system,
            tools=agent.tool_specs,
            parallel_tool_calls=agent.parallel_tool_calls if agent.tool_specs else None,
            effort=agent.effort,
            output_schema=agent.output_schema,
            cache_hints=agent.cache_hints,
            max_output_tokens=max_out,
            temperature=agent.temperature,
            metadata=step.info.metadata(),
        )

    def _limits(self, policy: ContextPolicy, request: Request) -> tuple[int, int, int]:
        """(input budget: window minus reserved output, estimate above which the context
        is edited, estimate an edit aims below)."""
        caps = self.agent.model.capabilities
        window = policy.context_window or caps.context_window
        reserved = request.max_output_tokens or min(
            caps.default_max_output_tokens, caps.max_output_tokens
        )
        budget = max(1, window - reserved)
        return budget, policy.trigger(window, reserved), policy.goal(window, reserved)

    async def _estimate(self, state: AgentState, step: _Step, ctx: ContextState) -> int:
        policy = self.agent.context_policy
        assert policy is not None
        request = await self._build_request(state, step, ctx)
        return calibrated(policy.counter.count(request), ctx.ratio)

    async def _edit_context(
        self,
        step: _Step,
        state: AgentState,
        turn: int,
        ctx: ContextState,
        before: int,
        limits: tuple[int, int, int],
    ) -> Command[Any] | None:
        """Clear old tool results, then (still over the goal) compact older turns; the
        edit is committed and the model node re-entered, so a kill after it never redoes
        (or re-pays) it. None: nothing could be edited (the call goes ahead as it is)."""
        policy = self.agent.context_policy
        assert policy is not None
        budget, trigger, goal = limits
        info = step.info
        span = f"{info.invocation_id}/{turn}/context"
        stored = _load(state)
        new = ctx.model_copy(deep=True)
        update: dict[str, Any] = {}
        ids = clearable(stored, new, policy)
        if ids:
            new.cleared = [*new.cleared, *ids]
            new.clearings += 1
            after = await self._estimate(state, step, new)
            step.events.emit(
                ContextCleared,
                span_id=span,
                parent_span_id=info.span_id,
                turn=turn,
                message_ids=ids,
                tokens_before=before,
                tokens_after=after,
                trigger=trigger,
                goal=goal,
            )
            before = after
        ids = compactable(stored, new, policy) if before > goal and policy.compact else []
        if ids and new.summary_failures >= MAX_SUMMARY_FAILURES:
            ids = []  # the summariser failed twice on this thread: clearing only
        if ids:
            # Compact only if it helps: under the goal (when already under the trigger),
            # else under the trigger, else at least into the window. When the turns that
            # are always kept fill that by themselves, a compaction would cost a call on
            # nearly every turn and gain nothing. The summary is assumed half its budget.
            placeholder = "x" * max(len(new.summary or ""), 2 * policy.summary_max_tokens)
            projected = await self._estimate(
                state,
                step,
                new.model_copy(
                    update={"compacted": [*new.compacted, *ids], "summary": placeholder}
                ),
            )
            needed = goal if before <= trigger else trigger
            fits = projected <= needed or (before > budget and projected <= budget)
            if not fits:
                ids = []
        if ids:
            summary = await self._summarise(step, stored, new, ids)
            if summary is None:
                new.summary_failures += 1
            else:
                text, used = summary
                new.compacted = [*new.compacted, *ids]
                new.summary = text
                new.compactions += 1
                after = await self._estimate(state, step, new)
                step.events.emit(
                    ContextCompacted,
                    span_id=span,
                    parent_span_id=info.span_id,
                    turn=turn,
                    message_ids=ids,
                    tokens_before=before,
                    tokens_after=after,
                    trigger=trigger,
                    goal=goal,
                    summary_chars=len(text),
                    usage=used,
                )
                usage = Usage.model_validate(state.get("agent_usage") or {}) + used
                update["agent_usage"] = usage.model_dump(mode="json")
        if new == ctx:
            return None
        return Command(
            update=step.commit(agent_context=new.model_dump(mode="json"), **update),
            goto="model",
        )

    async def _summarise(
        self, step: _Step, stored: list[StoredMessage], ctx: ContextState, ids: list[str]
    ) -> tuple[str, Usage] | None:
        """One model call summarising ``ids`` (and the previous summary) from the
        **original** messages (cleared tool results included: the stored history keeps
        them), each tool result cut to fit the summariser's window. A summary cut at its
        output limit is kept (marked). None when the call fails or answers nothing."""
        agent = self.agent
        policy = agent.context_policy
        assert policy is not None
        caps = agent.model.capabilities
        wanted = set(ids)
        part = to_model([m for m in stored if m.id in wanted], now=agent.now())
        window = policy.context_window or caps.context_window
        out = min(policy.summary_max_tokens, caps.max_output_tokens)
        fits = int(0.9 * (window - out))

        def build(result_chars: int, max_chars: int | None) -> Request:
            transcript = render_transcript(part, result_chars=result_chars)
            text = summary_request_text(ctx.summary, transcript, max_chars or len(transcript))
            return Request(
                messages=[Message.user(text)],
                system=policy.summary_system,
                max_output_tokens=out,
                effort="none" if "none" in caps.effort_levels else None,
                metadata={**step.info.metadata(), "call_purpose": COMPACTION_PURPOSE},
            )

        def size(request: Request) -> int:
            return calibrated(policy.counter.count(request), ctx.ratio)

        result_chars = RESULT_CHARS
        request = build(result_chars, None)
        while size(request) > fits and result_chars > MIN_RESULT_CHARS:
            result_chars //= 2  # cut every tool result shorter first...
            request = build(result_chars, None)
        max_chars = len(request.messages[0].text)
        while size(request) > fits and max_chars > 500:
            max_chars = int(max_chars * 0.7)  # ...then drop the oldest part
            request = build(result_chars, max_chars)
        try:
            response = await agent.model.complete(request)
        except LLMError as err:
            step.charge_partial(Usage())
            if self._propagates(err):
                raise
            log.warning("agent %s: the compaction call failed: %s", step.info.agent, err)
            return None
        step.charge_partial(response.usage)
        summary = response.message.text.strip()
        if not summary:
            log.warning(
                "agent %s: the compaction call gave no summary (%s)",
                step.info.agent,
                response.stop_reason.value,
            )
            return None
        if response.stop_reason is not ModelStopReason.END_TURN:
            summary += f"\n[summary cut short: {response.stop_reason.value}]"
        return summary, response.usage

    async def _call_model(
        self,
        step: _Step,
        state: AgentState,
        request: Request,
        turn: int,
        estimate: int | None = None,
    ) -> tuple[Response, LLMError | None] | Command[Any]:
        """Call the model. Returns the response (and the ``UnusableAnswerError`` it came
        with, if any), or the ``Command`` that stops the run (deadline, model error).
        Bug-class errors propagate."""
        agent = self.agent
        info = step.info
        span = f"{info.invocation_id}/{turn}/model"
        started = step.events.emit(
            ModelCallStarted,
            span_id=span,
            parent_span_id=info.span_id,
            turn=turn,
            provider=agent.model.provider,
            model=agent.model.model,
            streamed=agent.streaming,
            messages=len(request.messages),
            input_tokens_estimate=estimate,
        )

        def finished(response: Response | None = None, **kw: Any) -> None:
            step.events.emit(
                ModelCallFinished,
                span_id=span,
                parent_span_id=info.span_id,
                turn=turn,
                provider=(response.provider if response else "") or agent.model.provider,
                model=(response.model if response else "") or agent.model.model,
                **kw,
            )

        spent = _Spent()
        try:
            response = await _with_deadline(
                self._invoke_model(step, request, turn, span, started.seq, spent), step.scope
            )
        except _DeadlineExceeded:
            step.charge_partial(spent.usage)
            finished(error=ErrorInfo(type="DeadlineExceeded", message="time budget reached"))
            return self._deadline_stop(step, turn - 1)
        except LLMError as err:
            step.charge_partial(spent.usage)
            resp = getattr(err, "response", None)
            if (
                isinstance(err, UnusableAnswerError)
                and not isinstance(err, SchemaValidationError)
                and isinstance(resp, Response)
            ):
                self._remember_error(info.invocation_id, err)
                finished(resp, **_finished_fields(resp, err))
                return resp, err  # an answer with a stop reason; classified by the caller
            finished(resp if isinstance(resp, Response) else None, error=ErrorInfo.of(err))
            if self._propagates(err):
                raise
            self._remember_error(info.invocation_id, err)
            if isinstance(err, SchemaValidationError) and isinstance(resp, Response):
                return self._invalid_output(step, state, turn, resp, err)
            reason = (
                StopReason.CONTEXT_LENGTH
                if isinstance(err, ContextLengthError)
                else StopReason.MODEL_ERROR
            )
            return self._stop(
                step,
                StopInfo(reason=reason, detail=str(err), turn=turn - 1, error=ErrorInfo.of(err)),
            )
        except BaseException:
            step.charge_partial(spent.usage)
            raise
        finished(response, **_finished_fields(response, None))
        return response, None

    async def _invoke_model(
        self, step: _Step, request: Request, turn: int, span: str, seq: int, spent: _Spent
    ) -> Response:
        model = self.agent.model
        if not self.agent.streaming:
            return await model.complete(request)
        info = step.info
        final: Response | None = None
        n = 0

        def delta(**kw: Any) -> None:
            nonlocal n
            step.events.delta(
                seq=seq, span_id=span, parent_span_id=info.span_id, turn=turn, delta_index=n, **kw
            )
            n += 1

        async with aclosing(model.stream(request)) as events:
            async for ev in events:
                if isinstance(ev, TextDelta):
                    delta(kind="text", index=ev.index, text=ev.text)
                elif isinstance(ev, ReasoningDelta):
                    delta(kind="reasoning", index=ev.index, text=ev.text)
                elif isinstance(ev, ToolCallArgsDelta):
                    delta(kind="tool_call_args", index=ev.index, text=ev.delta)
                elif isinstance(ev, BlockStart) and ev.kind == "tool_call":
                    delta(
                        kind="tool_call_start",
                        index=ev.index,
                        tool_call_id=ev.tool_call_id,
                        tool_name=ev.tool_name,
                    )
                elif isinstance(ev, UsageUpdate):
                    spent.usage = ev.usage  # cumulative for the current attempt
                elif isinstance(ev, StreamRestart):
                    # A structured-output repair's final usage includes the first attempt;
                    # a router fallback's does not (the ledger, when given, is exact).
                    spent.usage = Usage()
                    step.events.emit(
                        ModelStreamRestarted,
                        span_id=span,
                        parent_span_id=info.span_id,
                        turn=turn,
                        reason=ev.reason,
                    )
                elif isinstance(ev, MessageEnd):
                    final = ev.response
        if final is None:
            raise AdapterError("stream ended without MessageEnd")
        return final

    def _classify(
        self,
        state: AgentState,
        response: Response,
        error: LLMError | None,
        turn: int,
        base: dict[str, Any],
    ) -> StopInfo | None:
        """The stop a response causes (None: run its tool calls). Updates ``base`` with
        ``agent_output`` / ``agent_truncations``."""
        agent = self.agent
        sr = response.stop_reason
        calls = response.message.tool_calls
        common: dict[str, Any] = {
            "turn": turn,
            "model_stop_reason": sr.value,
            "error": ErrorInfo.of(error) if error is not None else None,
        }
        if not calls:
            base["agent_truncations"] = 0
            if sr in (ModelStopReason.END_TURN, ModelStopReason.STOP_SEQUENCE):
                output = None
                if agent.output_schema is not None and response.parsed is not None:
                    output = to_jsonable_python(response.parsed)
                base["agent_output"] = output
                return StopInfo(reason=StopReason.COMPLETED, **common)
            if sr is ModelStopReason.MAX_TOKENS:
                detail = "the answer was cut at max_output_tokens"
                return StopInfo(reason=StopReason.MAX_TOKENS, detail=detail, **common)
            if sr in (ModelStopReason.REFUSAL, ModelStopReason.CONTENT_FILTER):
                detail = f"the model declined ({sr.value})"
                return StopInfo(reason=StopReason.REFUSAL, detail=detail, **common)
            if sr is ModelStopReason.CONTEXT_LENGTH:
                detail = "the context window is full"
                return StopInfo(reason=StopReason.CONTEXT_LENGTH, detail=detail, **common)
            detail = f"unexpected stop reason {sr.value!r}"
            return StopInfo(reason=StopReason.MODEL_ERROR, detail=detail, **common)

        if sr in (
            ModelStopReason.REFUSAL,
            ModelStopReason.CONTENT_FILTER,
            ModelStopReason.CONTEXT_LENGTH,
        ):
            reason = (
                StopReason.CONTEXT_LENGTH
                if sr is ModelStopReason.CONTEXT_LENGTH
                else StopReason.REFUSAL
            )
            detail = f"stopped ({sr.value}) with tool calls pending"
            return StopInfo(reason=reason, detail=detail, **common)
        if sr is ModelStopReason.MAX_TOKENS:
            truncations = state.get("agent_truncations", 0) + 1
            base["agent_truncations"] = truncations
            if agent.on_max_tokens == "stop" or truncations >= agent.max_consecutive_truncations:
                detail = (
                    f"cut at max_output_tokens with {len(calls)} tool call(s) pending "
                    f"({truncations} time(s) in a row)"
                )
                return StopInfo(reason=StopReason.MAX_TOKENS, detail=detail, **common)
            return None
        base["agent_truncations"] = 0
        return None

    def _check_loop(
        self,
        step: _Step,
        state: AgentState,
        turn: int,
        calls: list[ToolCallBlock],
        base: dict[str, Any],
    ) -> StopInfo | ToolStepState | None:
        """Loop detection before anything runs: a stop, a batch whose looping calls are
        already answered with the nudge (the others run), or None."""
        settings = self.agent.loop_detection
        loop = LoopState.model_validate(state.get("agent_loop") or {})
        keys = [self.agent.executor.call_key(c) for c in calls]
        finding = detect(
            loop.history,
            list(zip(keys, (c.name for c in calls), strict=True)),
            settings,
            repeatable=self.agent.tools.is_repeatable,
        )
        if finding is None:
            return None
        info = step.info
        stop = settings.on_detect == "stop" or loop.nudges >= settings.max_nudges
        step.events.emit(
            LoopDetected,
            span_id=f"{info.invocation_id}/{turn}/model",
            parent_span_id=info.span_id,
            turn=turn,
            kind=finding.kind,
            tools=list(finding.tools),
            repeats=finding.repeats,
            period=finding.period,
            action="stop" if stop else "nudge",
        )
        if stop:
            return StopInfo(
                reason=StopReason.LOOP_DETECTED,
                detail=f"{finding.kind} of {list(finding.tools)} "
                f"({finding.repeats} times, period {finding.period})",
                turn=turn,
                loop=finding.as_dict(),
            )
        looping = _looping_calls(calls, keys, finding)
        text = settings.nudge_text.format(tool=", ".join(finding.tools), repeats=finding.repeats)
        ts = self._tool_step(step, turn, calls, None, f"{info.invocation_id}:{turn}:assistant")
        for c in looping:
            ts.answer(c, ToolOutcome.NOT_EXECUTED, text)
        loop.nudges += 1
        base["agent_loop"] = loop.model_dump(mode="json")
        return ts.state

    def _propagates(self, err: BaseException) -> bool:
        if isinstance(err, ContextLengthError):
            return False
        return isinstance(err, self.agent.propagate_errors)

    def _invalid_output(
        self, step: _Step, state: AgentState, turn: int, resp: Response, err: LLMError
    ) -> Command[Any]:
        info = step.info
        text = drop_empty_text(resp.message).text
        new = (
            [
                _dump(
                    self._stored(
                        Message(role=Role.ASSISTANT, content=[TextBlock(text=text)]),
                        f"{info.invocation_id}:{turn}:assistant",
                        info,
                    )
                )
            ]
            if text
            else []
        )
        step.charge_response(resp.usage)
        usage = Usage.model_validate(state.get("agent_usage") or {}) + resp.usage
        return self._stop(
            step,
            StopInfo(
                reason=StopReason.INVALID_OUTPUT,
                detail=str(err),
                turn=turn,
                model_stop_reason=resp.stop_reason.value,
                error=ErrorInfo.of(err),
            ),
            agent_messages=new,
            agent_turns=turn,
            agent_usage=usage.model_dump(mode="json"),
        )

    # ------------------------------------------------------------------ node: tools

    async def _tools(self, state: AgentState, runtime: Runtime[_Live]) -> Command[Any]:
        """Budget check, then one entry of the tool-step protocol (``kit.tools.step``),
        under the time budget's deadline; route back here until the batch is done."""
        step = _Step.from_state(self, state, self._live(runtime))
        info = step.info
        last = _load(state)[-1]
        calls = _tool_calls(last)
        if last.role is not Role.ASSISTANT or not calls:
            raise RuntimeError("tools node reached without pending tool calls (a loop bug)")
        turn = state.get("agent_turns", 0)
        span = f"{info.invocation_id}/{turn}/tools"
        ts = self._tool_step(step, turn, calls, state.get("agent_batch"), last.id)

        trip = step.scope.check()
        if trip is not None:
            step.events.emit(
                BudgetTripped,
                span_id=span,
                parent_span_id=info.span_id,
                trip=trip,
                where="before_tools",
            )
            batch = ts.stop(f"the {trip.kind} budget ran out")
            return self._finish_stopped(step, state, turn, batch, _trip_stop(trip, turn))

        emitter = step.events
        parent_ctx = contextvars.copy_context()
        link = ParentLink(
            run_id=info.run_id,
            stage=info.stage,
            invocation_id=info.invocation_id,
            root_invocation_id=info.root_invocation_id,
            span_id=span,
            depth=info.depth,
            labels=info.labels,
            budget=step.scope,
            forward=lambda ev: parent_ctx.run(emitter.deliver, ev),
        )
        try:
            with parent_scope(link):
                before = step.scope.used()
                result = await ts.advance(
                    run=lambda work: _with_deadline(work, step.scope),
                    approval=lambda asked: self._approval_wait(asked, step),
                    # a sub-agent charged tokens / dollars into this scope, then paused:
                    # save the charge before the pause (LangGraph drops the step's writes)
                    charged=lambda: _charged_since(step.scope, before),
                )
        except _DeadlineExceeded:
            trip = step.scope.deadline_trip()
            step.events.emit(
                BudgetTripped,
                span_id=span,
                parent_span_id=info.span_id,
                trip=trip,
                where="deadline",
            )
            batch = ts.stop("the time budget ran out", maybe_running=ts.running)
            return self._finish_stopped(step, state, turn, batch, _trip_stop(trip, turn))
        if result.batch is None:
            return Command(
                update=step.commit(agent_batch=ts.state.model_dump(mode="json")), goto="tools"
            )
        return self._complete_batch(step, state, turn, result.batch, calls)

    async def _approval_wait(self, asked: Awaitable[Any], step: _Step) -> Any:
        """A callback approver deciding: not running time (like an interrupt pause), and
        bounded by ``Agent.approval_timeout_s`` (``TimeoutError`` denies the batch)."""
        step.scope.stop()
        try:
            return await _within(
                asked, self.agent.clock, self.agent.approval_timeout_s, TimeoutError
            )
        finally:
            step.scope.start()

    def _tool_step(
        self,
        step: _Step,
        turn: int,
        calls: list[ToolCallBlock],
        saved: Any,
        batch_id: str,
    ) -> ToolStep:
        """A :class:`~kit.tools.ToolStep` whose observer turns its callbacks into events."""
        info = step.info
        events = step.events
        span = f"{info.invocation_id}/{turn}/tools"
        callback_mode = self.agent.executor.approver is not None

        def started(cs: list[ToolCallBlock]) -> None:
            events.emit(
                ToolBatchStarted,
                span_id=span,
                parent_span_id=info.span_id,
                turn=turn,
                calls=[_ref(c) for c in cs],
            )

        def requested(requests: list[ApprovalRequest], payload: dict[str, Any]) -> None:
            events.emit(
                ApprovalRequested,
                span_id=span,
                parent_span_id=info.span_id,
                turn=turn,
                requests=[r.model_dump(mode="json") for r in requests],
            )

        def decided(
            requests: list[ApprovalRequest], decisions: dict[str, ApprovalDecision]
        ) -> None:
            if callback_mode:
                requested(requests, {})
            else:
                # Interrupt mode: this entry re-executed after the pause; the request event
                # took this seq on the attempt that paused.
                events.next_seq += 1
            by_id = {r.call_id: r for r in requests}
            events.emit(
                ApprovalDecided,
                span_id=span,
                parent_span_id=info.span_id,
                turn=turn,
                decisions=[
                    {
                        "call_id": cid,
                        "approved": d.approved,
                        "reason": d.reason,
                        "bound": d.idempotency_key is not None
                        and d.idempotency_key == by_id[cid].idempotency_key,
                    }
                    for cid, d in decisions.items()
                ],
            )

        def paused(interrupts: list[Interrupt]) -> None:
            events.notify(
                RunPaused,
                span_id=info.span_id,
                parent_span_id=info.parent_span_id,
                turn=turn,
                interrupts=[to_jsonable_python(i.value) for i in interrupts],
                interrupt_ids=[i.id for i in interrupts],
            )

        def call_started(start: ToolCallStart) -> None:
            events.emit(
                ToolCallStarted,
                span_id=f"{span}/{start.call_id}",
                parent_span_id=span,
                turn=turn,
                call_id=start.call_id,
                tool=start.tool,
                index=start.index,
                idempotency_key=start.idempotency_key,
                side_effect=start.side_effect.value,
            )

        def finished(r: ToolExecution) -> None:
            if r.outcome is ToolOutcome.INTERNAL_ERROR:
                log.warning(
                    "tool %r (call %s) failed: %s: %s",
                    r.tool,
                    r.call_id,
                    r.error_type,
                    r.error_detail,
                )
            events.emit(
                ToolCallFinished,
                span_id=f"{span}/{r.call_id}",
                parent_span_id=span,
                turn=turn,
                call_id=r.call_id,
                tool=r.tool,
                outcome=r.outcome.value,
                is_error=r.result.is_error,
                duration_ms=r.duration_ms,
                idempotency_key=r.idempotency_key,
                side_effect=r.side_effect.value if r.side_effect else None,
                error_type=r.error_type,
                approved=r.approval.approved if r.approval is not None else None,
                deduplicated_of=r.deduplicated_of,
                items=list(r.items),
            )

        def recovered(lost: list[ToolCallBlock]) -> None:
            events.emit(
                RepairApplied,
                span_id=span,
                parent_span_id=info.span_id,
                reason="the process stopped while these calls were running",
                actions=[{"kind": "lost_call", "tool_call_id": c.id} for c in lost],
            )

        return ToolStep(
            self.agent.executor,
            calls,
            saved,
            batch_id=batch_id,
            runtime=self._step_runtime,
            observer=StepObserver(
                started=started,
                call_started=call_started,
                approval_requested=requested,
                approval_decided=decided,
                paused=paused,
                finished=finished,
                recovered=recovered,
            ),
        )

    def _tool_message(
        self, step: _Step, state: AgentState, turn: int, batch: ToolBatch
    ) -> tuple[dict[str, Any], list[Any]]:
        """The ONE tool message answering every call, and the items collected so far."""
        msg = batch.message
        assert msg is not None
        stored = self._stored(msg, f"{step.info.invocation_id}:{turn}:tool", step.info)
        return _dump(stored), [*(state.get("agent_items") or []), *batch.items]

    def _complete_batch(
        self,
        step: _Step,
        state: AgentState,
        turn: int,
        batch: ToolBatch,
        calls: list[ToolCallBlock],
    ) -> Command[Any]:
        message, items = self._tool_message(step, state, turn, batch)
        loop = LoopState.model_validate(state.get("agent_loop") or {})
        loop.history.append(_observations(loop.history, batch, calls))
        return Command(
            update=step.commit(
                agent_messages=[message],
                agent_batch=None,
                agent_loop=loop.model_dump(mode="json"),
                agent_items=items,
            ),
            goto="model",
        )

    def _finish_stopped(
        self, step: _Step, state: AgentState, turn: int, batch: ToolBatch, stop: StopInfo
    ) -> Command[Any]:
        """Stop mid-batch with every call answered (see :meth:`ToolStep.stop`)."""
        message, items = self._tool_message(step, state, turn, batch)
        return self._stop(step, stop, agent_messages=[message], agent_batch=None, agent_items=items)

    # ------------------------------------------------------------------ node: finalize

    async def _finalize(self, state: AgentState, runtime: Runtime[_Live]) -> dict[str, Any]:
        step = _Step.from_state(self, state, self._live(runtime))
        info = step.info
        stored = _load(state)
        update: dict[str, Any] = {}
        history = to_model(stored)
        problems = Request(messages=history).conversation_problems() if history else []
        if problems:
            repaired = repair_tool_calls(history, side_effects=self.agent.tools.side_effect_of)
            by_obj = {id(m): s for m, s in zip(history, stored, strict=True)}
            out = [
                _dump(by_obj[id(m)])
                if id(m) in by_obj
                else _dump(self._stored(m, f"{info.invocation_id}:repair:{i}", info))
                for i, m in enumerate(repaired.messages)
            ]
            update["agent_messages"] = {"replace": out}
            step.events.emit(
                RepairApplied,
                span_id=info.span_id,
                parent_span_id=info.parent_span_id,
                reason="the history did not validate when the run stopped",
                actions=[
                    {"kind": a.kind, "tool_call_id": a.tool_call_id, "detail": a.detail}
                    for a in repaired.actions
                ],
            )
            if repaired.unrepaired:
                log.error("agent %s: unrepairable history: %s", info.agent, repaired.unrepaired)
        stop = (
            StopInfo.model_validate(state.get("agent_stop"))
            if state.get("agent_stop")
            else StopInfo(reason=StopReason.MODEL_ERROR, detail="stopped without a reason")
        )
        commit = step.commit(**update)
        snapshot = BudgetSnapshot.model_validate(commit["agent_budget"])
        step.events.emit(
            RunFinished,
            span_id=info.span_id,
            parent_span_id=info.parent_span_id,
            stop=stop,
            turns=state.get("agent_turns", 0),
            usage=Usage.model_validate(state.get("agent_usage") or {}),
            elapsed_s=snapshot.usage.seconds,
            budget=snapshot.usage,
        )
        commit["agent_event_seq"] = step.events.next_seq
        return commit

    # ------------------------------------------------------------------ helpers

    def _stop(self, step: _Step, stop: StopInfo, **update: Any) -> Command[Any]:
        return Command(
            update=step.commit(agent_stop=stop.model_dump(mode="json"), **update),
            goto="finalize",
        )

    def _deadline_stop(self, step: _Step, turn: int) -> Command[Any]:
        trip = step.scope.deadline_trip()
        step.events.emit(
            BudgetTripped,
            span_id=step.info.span_id,
            parent_span_id=step.info.parent_span_id,
            trip=trip,
            where="deadline",
        )
        return self._stop(step, _trip_stop(trip, turn))

    def _answer_unexecuted(
        self, step: _Step, turn: int, calls: list[ToolCallBlock], reason: str
    ) -> dict[str, Any]:
        """Answer every call "not executed" (a stop before the batch ran)."""
        ts = self._tool_step(step, turn, calls, None, f"{step.info.invocation_id}:{turn}:assistant")
        msg = ts.stop(reason).message
        assert msg is not None
        return _dump(self._stored(msg, f"{step.info.invocation_id}:{turn}:tool", step.info))

    def _stored(
        self, message: Message, msg_id: str, info: RunInfo, usage_id: str | None = None
    ) -> StoredMessage:
        return to_stored(
            message,
            id=msg_id,
            created_at=self.agent.now(),
            agent=info.agent,
            stage=info.stage,
            usage_id=usage_id,
            offload=self.agent.artifact_offloader,
        )


class AgentStream:
    """Async iterator over a run's events; :attr:`result` is set once it is exhausted.

    The thread is busy (:class:`ThreadBusyError` for a second runner) until the
    iteration ends **or the stream is closed**. A consumer that may stop early should
    close it, so the run is cancelled and the thread released at once::

        async with app.stream("task") as events:      # or contextlib.aclosing(...)
            async for event in events:
                if done(event):
                    break                               # closed on leaving the block
    """

    def __init__(
        self,
        app: AgentApp,
        payload: Any,
        thread_id: str,
        live: _Live,
        *,
        include_deltas: bool,
        events: bool,
    ) -> None:
        self.app = app
        self.thread_id = thread_id
        self._payload = payload
        self._live = live
        self._include_deltas = include_deltas
        self._events = events
        self.result: AgentResult | None = None
        self._gen: AsyncGenerator[Event, None] | None = None

    def __aiter__(self) -> AsyncIterator[Event]:
        if self._gen is None:
            self._gen = self._run()
        return self._gen

    async def aclose(self) -> None:
        """Stop the run (if still going) and release the thread."""
        if self._gen is not None:
            await self._gen.aclose()

    async def __aenter__(self) -> AgentStream:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def _run(self) -> AsyncGenerator[Event, None]:
        key = (id(self.app.graph.checkpointer), self.thread_id)
        with _BUSY_LOCK:
            if key in _BUSY:
                raise ThreadBusyError(
                    f"thread {self.thread_id!r} already has an active run in this process; "
                    "wait for it to finish (a second runner could act on stale state)"
                )
            _BUSY.add(key)
        try:
            async with thread_lease(self.app.graph.checkpointer, self.thread_id):
                async for event in self._drive():
                    yield event
        finally:
            with _BUSY_LOCK:
                _BUSY.discard(key)

    async def _drive(self) -> AsyncIterator[Event]:
        app = self.app
        config = app._config(self.thread_id)
        if isinstance(self._payload, _Resume):
            # Address the pending interrupt by id: a bare dict resume value would be read
            # as an {interrupt_id: value} map by LangGraph (e.g. an empty approval answer).
            snapshot = await app.graph.aget_state(config)
            pending = list(snapshot.interrupts)
            value = self._payload.value
            self._payload = Command(resume={pending[0].id: value} if len(pending) == 1 else value)
        if self._events:
            async for chunk in app.graph.astream(
                self._payload,
                config,
                context=self._live,
                stream_mode="custom",
                durability=app.durability,
            ):
                if not isinstance(chunk, Event):
                    continue
                if isinstance(chunk, ModelDelta) and not self._include_deltas:
                    continue
                yield chunk
        else:
            await app.graph.ainvoke(
                self._payload, config, context=self._live, durability=app.durability
            )
        self.result = await app.result(self.thread_id)


# =========================================================================== step helper


class _Step:
    """Per-step plumbing: identity, budget scope, event emitter, the commit."""

    def __init__(
        self,
        app: AgentApp,
        info: RunInfo,
        live: _Live,
        *,
        budget: dict[str, Any] | None,
        seq: int,
    ) -> None:
        agent = app.agent
        self.info = info
        self.live = live
        self.events = EventEmitter(
            envelope=info.envelope(),
            seq=seq,
            sinks=live.sinks,
            writer=get_stream_writer(),
            forward=live.forward,
            now=agent.now,
        )
        source, covers = agent.usage_source(info)
        self.scope = BudgetScope.restore(
            agent.budget,
            budget,
            name=f"agent:{info.agent}",
            parent=live.budget_parent,
            clock=agent.clock,
            source=source,
            source_covers_descendants=covers,
            count_descendant_turns=False,
        )
        self.scope.start()

    @classmethod
    def from_state(cls, app: AgentApp, state: AgentState, live: _Live) -> _Step:
        return cls(
            app,
            RunInfo.model_validate(state.get("agent_run")),
            live,
            budget=state.get("agent_budget"),
            seq=state.get("agent_event_seq", 0),
        )

    def charge_response(self, usage: Usage) -> None:
        """One model turn; its tokens unless a usage source (the ledger) counts them."""
        self.scope.charge(turns=1)
        if self.scope.has_source:
            self.scope.sync()
        else:
            self.scope.charge(tokens=usage.total_tokens)

    def charge_partial(self, usage: Usage) -> None:
        """Usage of a call that did not complete (a broken / cancelled stream)."""
        if self.scope.has_source:
            self.scope.sync()
        elif usage.total_tokens:
            self.scope.charge(tokens=usage.total_tokens)

    def commit(self, **update: Any) -> dict[str, Any]:
        self.scope.sync()
        update["agent_budget"] = self.scope.snapshot().model_dump(mode="json")
        update["agent_event_seq"] = self.events.next_seq
        return update


# =========================================================================== functions


def _as_messages(input: str | Message | Sequence[Message]) -> list[Message]:  # noqa: A002
    if isinstance(input, str):
        return [Message.user(input)]
    if isinstance(input, Message):
        return [input]
    return list(input)


def _finished_fields(response: Response, error: LLMError | None) -> dict[str, Any]:
    return {
        "usage": response.usage,
        "latency_ms": response.latency_ms,
        "stop_reason": response.stop_reason.value,
        "request_id": response.request_id,
        "tool_calls": [_ref(c) for c in response.message.tool_calls],
        "error": ErrorInfo.of(error) if error is not None else None,
    }


def _ref(call: ToolCallBlock) -> ToolCallRef:
    return ToolCallRef(
        id=call.id, name=call.name, invalid_arguments=call.invalid_arguments is not None
    )


def _context(state: AgentState) -> ContextState:
    return ContextState.model_validate(state.get("agent_context") or {})


def _load(state: AgentState) -> list[StoredMessage]:
    return [StoredMessage.model_validate(m) for m in state.get("agent_messages") or []]


def _dump(message: StoredMessage) -> dict[str, Any]:
    return message.model_dump(mode="json")


def _tool_calls(message: StoredMessage) -> list[ToolCallBlock]:
    return [b for b in message.content if isinstance(b, ToolCallBlock)]


def _looping_calls(
    calls: list[ToolCallBlock], keys: list[str], finding: LoopFinding
) -> list[ToolCallBlock]:
    """The calls a finding is about (a repeat: that key; a cycle: the turn's calls)."""
    wanted = set(finding.keys)
    return [c for c, k in zip(calls, keys, strict=True) if k in wanted]


def _observations(
    history: list[list[Observation]], batch: ToolBatch, calls: list[ToolCallBlock]
) -> list[Observation]:
    """The turn's loop-detection observations. A nudged call did not run: it is recorded
    with the result it had last time, so repeating it after the nudge is detected again."""
    out: list[Observation] = []
    for c, r in zip(calls, batch.records, strict=True):
        if r.outcome is ToolOutcome.NOT_EXECUTED:
            previous = next(
                (o[2] for turn in reversed(history) for o in turn if o[0] == r.call_key), None
            )
            out.append((r.call_key, c.name, previous))
        else:
            out.append((r.call_key, c.name, result_hash(r.result)))
    return out


def _charged_since(scope: BudgetScope, before: BudgetUsage) -> bool:
    used = scope.used()
    return used.tokens != before.tokens or used.dollars != before.dollars


def _trip_stop(trip: BudgetTrip, turn: int) -> StopInfo:
    return StopInfo(reason=_TRIP_REASON[trip.kind], detail=str(trip), turn=turn, budget_trip=trip)


async def _with_deadline[T](awaitable: Awaitable[T], scope: BudgetScope) -> T:
    """Await ``awaitable``, cancelling it when the scope chain's time budget runs out
    (on the scope's clock, so tests can use a fake clock)."""
    return await _within(awaitable, scope.clock, scope.remaining_seconds(), _DeadlineExceeded)


async def _within[T](
    awaitable: Awaitable[T], clock: Clock, seconds: float | None, expired: type[Exception]
) -> T:
    """Await ``awaitable``; after ``seconds`` on ``clock`` cancel it and raise ``expired``."""
    if seconds is None:
        return await awaitable
    if seconds <= 0:
        if inspect.iscoroutine(awaitable):
            awaitable.close()
        raise expired
    task = asyncio.ensure_future(awaitable)
    timer = asyncio.ensure_future(clock.sleep(seconds))
    try:
        await asyncio.wait({task, timer}, return_when=asyncio.FIRST_COMPLETED)
    except BaseException:
        task.cancel()
        timer.cancel()
        with suppress(BaseException):
            await task
        raise
    if task.done():
        timer.cancel()
        with suppress(asyncio.CancelledError):
            await timer
        return task.result()
    task.cancel()
    with suppress(BaseException):
        await task
    raise expired
