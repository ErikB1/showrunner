"""A tool batch inside a LangGraph node: approvals, pauses and crash-durability.

This module is **the** implementation of "run one assistant turn's tool calls inside a
graph node" (the agent loop's tools node delegates to it; deterministic stage nodes
such as a spend batch without a model, or an approval gate, use it directly). It wraps
:meth:`ToolExecutor.execute <kit.tools.executor.ToolExecutor.execute>` in a protocol
whose state is plain JSON, persisted by the caller between steps.

**Run the graph with ``durability="sync"``** (``graph.ainvoke(..., durability="sync")``;
LangGraph's default is ``"async"``): an in-flight marker must be stored *before* its
side-effecting call runs. Inside a graph with a checkpointer, the step refuses to
commit a marker under any other durability (:class:`ToolStepDurabilityError`) instead
of silently losing at-most-once. **``batch_id`` must be unique per batch** (e.g. the
assistant message id, or run id + stage + attempt): a stored state is reused only by
the batch with the same id, so a new run must use a new id.

The protocol
------------
A node calls :meth:`ToolStep.advance` once per entry. Each call does **one** unit of
work and returns a :class:`ToolStepResult`: either the finished
:class:`~kit.tools.executor.ToolBatch` (one result per call, in call order), or a new
:class:`ToolStepState` that the node must persist before routing **straight back to
itself** (``paused``). The units, in order:

1. **Approvals, once, up front, for the whole batch**, before any call runs:
   ``approvals_needed()`` (pure), then

   * *interrupt mode* (default): one ``interrupt({"type": "tool_approval",
     "requests": [...]}, response_schema=...)``. The answer is validated **inside**
     ``interrupt()``, so a malformed answer raises ``pydantic.ValidationError`` from
     the resume and is not recorded: the pause can simply be answered again (an answer
     rejected after ``interrupt()`` returned would be replayed on every later resume
     and brick the thread). An approval must carry the request's ``idempotency_key``
     (``ApprovalRequest.approve()``, or the request echoed with ``"approved": true``);
     a bare boolean is rejected (unless the executor ``allow_unbound_approvals``);
   * *callback mode* (the executor has an ``approver=``): the approver is called once
     for the whole batch (a bare ``True`` from it is bound to the request it answers).

   Calls left without a decision are denied explicitly, so the executor never asks
   again. The decisions are persisted (``paused``) before anything runs.
2. **Recovery**: a side-effecting call found "running" under an in-flight marker whose
   token this process did not issue (the process that ran it died, or another runner
   claimed it) is answered ``LOST`` ("may or may not have executed") and **never
   re-run**.
3. **Segments**: the remaining calls run in segments, each committed before the next:
   a run of consecutive *concurrent* read-only calls, a run of consecutive concurrent
   side-effecting calls, or one non-concurrent call (writes / spends / irreversible
   calls by default, and every ``interrupts=True`` tool, so resume values always pair
   with the right question). Before a side-effecting segment runs, an **in-flight
   marker** is persisted (``paused``) with a token from the :class:`StepRuntime`; the
   next entry **claims** the token (removes it from the runtime) before executing, so
   any other entry seeing the marker treats the call as lost. Under ``stop_on_failure``
   a side-effecting call after a failed one is answered ``SKIPPED`` without running.
4. **Pauses**: only ``GraphInterrupt`` is a pause. If something new happened in this
   entry (a call finished, a call started for the first time, or a side-effecting call
   was running), the progress is persisted (``paused``) and the interrupting tool runs
   again on re-entry, pausing with nothing to lose; otherwise the interrupt
   propagates. So every observer callback fires in an entry whose state is persisted:
   ``started`` / ``call_started`` / ``finished`` are each delivered once per call. ``ParentCommand``
   (a handoff) and every other exception propagate **untouched**: control leaves the
   graph, so nothing is re-entered and no finished call runs twice.
5. Any other exception out of the segment (a deadline, cancellation, a bug) first
   folds the partial progress into :attr:`ToolStep.state` (so :meth:`ToolStep.stop`
   can still answer every call with what really happened), then propagates.

:meth:`ToolStep.stop` ends a batch early (a budget ran out, the run was abandoned): real
results for finished calls, ``LOST`` for calls that may have run, ``NOT_EXECUTED`` for
calls that certainly did not.

Guarantees
----------
=====================================  =============================================
situation                              side-effecting call (non-``read``)
=====================================  =============================================
pause / approval / re-entry (live)     runs once
process killed while it runs           **at most once**: answered ``LOST``, not re-run
process killed after its marker was    answered ``LOST`` ("may or may not have
stored but before it started           executed"), never re-run: a new process
                                       cannot tell it apart from the case above
                                       (``interrupt_before/after=["tools"]`` with an
                                       app rebuilt on resume does the same)
process killed before its marker       not run; run once if resumed, answered "not
was stored                             executed" if the batch is abandoned
two runners on one thread              at most once (the token is claimed per
                                       attempt); run one runner per thread anyway:
                                       the agent app refuses a second one in-process,
                                       across processes this needs a lease (the
                                       Postgres advisory lock)
=====================================  =============================================

Reads are at-least-once across a kill (they are simply re-run). With ``"async"`` /
``"exit"`` durability the marker may not be stored when the call runs, which would void
the at-most-once guarantee, hence :class:`ToolStepDurabilityError`. :meth:`ToolStep.stop`
answers a marked call ``NOT_EXECUTED`` when this process still holds its unclaimed token
(it certainly never started), ``LOST`` otherwise.

**Callback approvers.** ``ToolStep.advance(approval=...)`` wraps the approver call: the
agent loop uses it to stop the wall-clock budget while a human decides (the same as an
interrupt pause) and to bound the wait with an optional approval timeout; if the wrapper
raises ``TimeoutError`` every request is denied ("no decision within the approval
timeout"). Without a timeout a callback approver can wait indefinitely and holds the
process and the run meanwhile; the interrupt path is preferred for humans (the pause is
persisted, costs nothing while waiting, and survives a restart).

**A tool that is side-effecting and interrupts** (``interrupts=True``; asks, then
acts) gets its marker before its first run; when it pauses, the marker becomes
"paused", and a "paused" call is re-run on the next entry (that is how it receives the
answer). So: its code **before** ``interrupt()`` re-runs on every resume; its effect
**after** ``interrupt()`` returns is at most once against a kill *while it is
paused*, but **at-least-once** against a kill *during* the effect itself: on restart
the tool runs again, LangGraph either replays the recorded answer or asks again
(depending on whether the answer was stored before the kill), and the effect repeats
(tested). Such a tool should dedupe on
``ToolCallContext.idempotency_key``, or be split into an "ask" tool and an "act" tool.

Wiring
------
The node must leave **only** back to itself while a state is stored, and only
otherwise to the next node: never combine a static out-edge with ``Command(goto=...)``
(LangGraph *adds* ``goto`` to static edges, so the next node would run in parallel on
unanswered calls). :func:`add_tool_step_node` adds the node with exactly that
conditional edge; the agent loop routes with ``Command`` only (no static out-edge).
"""

from __future__ import annotations

import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from langgraph.config import get_config
from langgraph.errors import GraphBubbleUp, GraphInterrupt, is_invalid_resume
from langgraph.types import Interrupt, interrupt
from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from kit.llm.types import Message, ToolCallBlock
from kit.tools.executor import (
    ApprovalDecision,
    ApprovalDecisionError,
    ApprovalRequest,
    BatchProgress,
    CompletedCall,
    ToolBatch,
    ToolCallStart,
    ToolExecution,
    ToolExecutor,
)
from kit.tools.outcomes import (
    ToolOutcome,
    error_result,
    lost_text,
    not_executed_text,
    skipped_text,
    stop_on_failure_blocker,
)
from kit.tools.policy import SideEffect
from kit.tools.tool import Deps

__all__ = [
    "APPROVAL_INTERRUPT_TYPE",
    "DEFAULT_STEP_RUNTIME",
    "ApprovalAnswer",
    "ApprovalAnswerItem",
    "InFlight",
    "StepObserver",
    "StepRuntime",
    "ToolStep",
    "ToolStepDurabilityError",
    "ToolStepResult",
    "ToolStepState",
    "UnboundApprovalAnswer",
    "add_tool_step_node",
    "run_tool_step",
]

APPROVAL_INTERRUPT_TYPE = "tool_approval"

# LangGraph's configurable keys for the run's durability and checkpointer (stable names in
# the installed version; a node reads them through ``get_config()``).
_DURABILITY_KEY = "__pregel_durability"
_CHECKPOINTER_KEY = "__pregel_checkpointer"


class ToolStepDurabilityError(RuntimeError):
    """An in-flight marker would be committed while the graph runs with a durability
    other than ``"sync"``: it might not be stored before the call runs."""


def _require_sync_durability() -> None:
    """Refuse to commit a marker unless it is stored before the next step runs. Outside
    a graph, or in a graph without a checkpointer (nothing can be resumed), there is
    nothing to protect."""
    try:
        conf = get_config().get("configurable", {})
    except RuntimeError:
        return
    if conf.get(_CHECKPOINTER_KEY) is None:
        return
    durability = conf.get(_DURABILITY_KEY) or "async"  # LangGraph's default
    if durability != "sync":
        raise ToolStepDurabilityError(
            f"a side-effecting tool call needs durability='sync' to be at most once, but "
            f"the graph runs with durability={durability!r} (LangGraph's default is "
            "'async'): invoke it as graph.ainvoke(..., durability='sync')"
        )


_BARE_BOOL = (
    "a bare boolean is not an approval decision: send {'approved': true, "
    "'idempotency_key': <the request's key>} (ApprovalRequest.approve(), or the request "
    "echoed with 'approved': true)"
)


# --------------------------------------------------------------------------- answers


class UnboundApprovalAnswerItem(BaseModel):
    """One decision of an approval answer: lenient about extra keys (a UI may echo the
    request with ``approved`` added), strict about ``approved``; also accepts an
    :class:`~kit.tools.executor.ApprovalDecision`."""

    model_config = ConfigDict(extra="ignore", from_attributes=True)

    approved: StrictBool
    reason: str | None = None
    idempotency_key: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _no_bare_bool(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError(_BARE_BOOL)
        return v

    def decision(self) -> ApprovalDecision:
        return ApprovalDecision(
            approved=self.approved, reason=self.reason, idempotency_key=self.idempotency_key
        )


class ApprovalAnswerItem(UnboundApprovalAnswerItem):
    """One decision; an approval must carry the request's ``idempotency_key`` (it is
    bound to those exact arguments). Denials need no key."""

    @model_validator(mode="after")
    def _bound(self) -> ApprovalAnswerItem:
        if self.approved and not self.idempotency_key:
            raise ValueError(
                "an approval must carry the request's idempotency_key (it is bound to "
                "those exact arguments); use ApprovalRequest.approve() or echo the request"
            )
        return self


ApprovalAnswer = dict[str, ApprovalAnswerItem]
"""The resume value of an approval pause: ``{call_id: decision}`` (validated inside
``interrupt()``)."""

UnboundApprovalAnswer = dict[str, UnboundApprovalAnswerItem]
"""Same, for executors with ``allow_unbound_approvals=True``."""


# --------------------------------------------------------------------------- state


class InFlight(BaseModel):
    """In-flight marker of a side-effecting call."""

    model_config = ConfigDict(extra="forbid")

    token: str | None = None
    status: Literal["running", "paused"] = "running"


class ToolStepState(BaseModel):
    """What a node persists between entries of one batch (plain JSON)."""

    model_config = ConfigDict(extra="forbid")

    batch_id: str | None = None
    """Identifies the batch (e.g. the assistant message id); a state for another batch
    is ignored."""
    approvals_done: bool = False
    decisions: dict[str, ApprovalDecision] = Field(default_factory=lambda: {})
    completed: list[CompletedCall] = Field(default_factory=lambda: [])
    inflight: dict[str, InFlight] = Field(default_factory=lambda: {})
    started: bool = False
    started_calls: list[str] = Field(default_factory=lambda: [])
    """Calls whose start was reported (so a paused call re-running is not reported
    again)."""

    def done_ids(self) -> set[str]:
        return {c.call_id for c in self.completed}


class StepRuntime:
    """Process-local tokens of in-flight markers. Own one per process / app; markers
    with a token it did not issue (or already claimed) are treated as lost."""

    MAX_TOKENS = 65_536
    """Unclaimed tokens kept at most (oldest forgotten first: its marker then reads as
    lost, the safe side). :meth:`ToolStep.stop` discards a batch's unclaimed tokens."""

    def __init__(self) -> None:
        self._issued: OrderedDict[str, None] = OrderedDict()

    def issue(self) -> str:
        token = f"tok-{uuid.uuid4().hex}"
        self._issued[token] = None
        while len(self._issued) > self.MAX_TOKENS:
            self._issued.popitem(last=False)
        return token

    def discard(self, token: str | None) -> None:
        """Forget an unclaimed token (its call will never run)."""
        if token is not None:
            self._issued.pop(token, None)

    def __len__(self) -> int:
        return len(self._issued)

    def owns(self, token: str | None) -> bool:
        """Whether ``token`` was issued here and not yet claimed."""
        return token is not None and token in self._issued

    def claim(self, token: str | None) -> bool:
        """Take the token for this attempt; False if it is not ours (or already taken)."""
        if token is None or token not in self._issued:
            return False
        del self._issued[token]
        return True


DEFAULT_STEP_RUNTIME = StepRuntime()
"""Used by :func:`run_tool_step` when no runtime is given (one per process)."""


@dataclass
class StepObserver:
    """Optional callbacks for events (all sync; must not raise)."""

    started: Callable[[list[ToolCallBlock]], None] | None = None
    """The batch's first entry (once per batch)."""
    call_started: Callable[[ToolCallStart], None] | None = None
    """A call is about to run (the executor's start hook): once per call that actually
    starts, never again when a paused call re-runs on resume."""
    approval_requested: Callable[[list[ApprovalRequest], dict[str, Any]], None] | None = None
    """Right before the approval pause (requests and the interrupt payload)."""
    approval_decided: (
        Callable[[list[ApprovalRequest], dict[str, ApprovalDecision]], None] | None
    ) = None
    paused: Callable[[list[Interrupt]], None] | None = None
    """The batch pauses: the LangGraph interrupts (``id`` + ``value``: an approval payload
    or a tool's question)."""
    finished: Callable[[ToolExecution], None] | None = None
    """A call became final (ran, failed, or was answered by the step itself)."""
    recovered: Callable[[list[ToolCallBlock]], None] | None = None
    """Calls found running under a marker this process did not issue (answered lost)."""


@dataclass(frozen=True)
class ToolStepResult:
    """Either the finished batch, or a state to persist before re-entering the node."""

    batch: ToolBatch | None
    state: ToolStepState | None

    @property
    def paused(self) -> bool:
        """True: persist ``state`` and route straight back to the same node."""
        return self.batch is None


# --------------------------------------------------------------------------- the step


@dataclass
class _Segment:
    calls: list[ToolCallBlock]
    side_effecting: bool
    ids: set[str] = field(default_factory=set)


class ToolStep:
    """One node entry of the protocol (see the module docstring)."""

    def __init__(
        self,
        executor: ToolExecutor,
        calls: Sequence[ToolCallBlock] | Message,
        state: ToolStepState | Mapping[str, Any] | None = None,
        *,
        batch_id: str,
        runtime: StepRuntime | None = None,
        observer: StepObserver | None = None,
        deps: Deps | None = None,
    ) -> None:
        if not batch_id:
            raise ValueError("batch_id is required and must be unique per batch")
        self.executor = executor
        self.calls: list[ToolCallBlock] = (
            list(calls.tool_calls) if isinstance(calls, Message) else list(calls)
        )
        current = (
            state
            if isinstance(state, ToolStepState)
            else ToolStepState.model_validate(dict(state))
            if state
            else None
        )
        if current is None or current.batch_id != batch_id:
            current = ToolStepState(batch_id=batch_id)  # never reuse another batch's state
        self.state = current
        self.runtime = runtime if runtime is not None else DEFAULT_STEP_RUNTIME
        self.observer = observer if observer is not None else StepObserver()
        self.deps = deps
        self.running: set[str] = set()
        """Ids of the calls of the segment executing (or cut short) in this entry."""

    # ------------------------------------------------------------------ public

    async def advance(
        self,
        *,
        run: Callable[[Awaitable[ToolBatch]], Awaitable[ToolBatch]] | None = None,
        approval: Callable[[Awaitable[Any]], Awaitable[Any]] | None = None,
        charged: Callable[[], bool] | None = None,
    ) -> ToolStepResult:
        """Do the next unit of work. ``run`` wraps the executor call (e.g. a deadline);
        ``approval`` wraps a callback approver's call (e.g. to stop the clock and bound
        the wait; ``TimeoutError`` from it denies every request). ``charged`` tells
        whether usage was charged to the caller's budget during this entry (e.g. by a
        sub-agent run inside a tool): a pause after such a charge is persisted first,
        like any other progress, so the charge survives the pause."""
        executor = self.executor
        state = self.state
        if not state.approvals_done:
            needed = executor.approvals_needed(
                self.calls, completed=state.completed, decisions=state.decisions
            )
            if needed:
                decisions = await self._ask(needed, approval)
                state.decisions.update(decisions)
                state.approvals_done = True
                if self.observer.approval_decided:
                    self.observer.approval_decided(needed, decisions)
                return ToolStepResult(batch=None, state=state)
            state.approvals_done = True

        self._recover()
        if not state.started:
            state.started = True
            if self.observer.started:
                self.observer.started(self.calls)

        pending = [c for c in self.calls if c.id not in state.done_ids()]
        if not pending:
            return ToolStepResult(batch=self._batch(), state=None)
        segment = self._segment(pending)

        if segment.side_effecting:
            if executor.stop_on_failure and self._skip_blocked(segment):
                return ToolStepResult(batch=None, state=state)
            unmarked = [c for c in segment.calls if c.id not in state.inflight]
            if unmarked:
                _require_sync_durability()
                for c in unmarked:
                    state.inflight[c.id] = InFlight(token=self.runtime.issue())
                return ToolStepResult(batch=None, state=state)
            for c in segment.calls:
                marker = state.inflight[c.id]
                if marker.status == "running" and not self.runtime.claim(marker.token):
                    # Claimed by another entry of this process meanwhile: never run twice.
                    self._answer(c, ToolOutcome.LOST, self._lost(c))
                    return ToolStepResult(batch=None, state=state)

        progress = BatchProgress()
        self.running = {c.id for c in segment.calls}
        new_starts: list[str] = []

        def on_start(start: ToolCallStart) -> None:
            if start.call_id in state.started_calls:
                return  # a paused call running again on resume
            state.started_calls.append(start.call_id)
            new_starts.append(start.call_id)
            if self.observer.call_started:
                self.observer.call_started(start)

        work = executor.execute(
            segment.calls,
            deps=self.deps,
            decisions=dict(state.decisions),
            completed=state.completed,
            progress=progress,
            on_call_start=on_start,
        )
        try:
            result = await (run(work) if run is not None else work)
        except GraphInterrupt as pause:
            self._take(progress.new_records)
            was_running = [
                c.id
                for c in segment.calls
                if c.id in state.inflight
                and state.inflight[c.id].status == "running"
                and c.id not in state.done_ids()
            ]
            spent = charged is not None and charged()
            if not progress.new_records and not was_running and not new_starts and not spent:
                if self.observer.paused:
                    self.observer.paused(list(pause.args[0]))
                raise  # nothing new happened: pausing loses nothing
            for cid in was_running:
                state.inflight[cid].status = "paused"
            self._clear_markers()
            return ToolStepResult(batch=None, state=state)
        except GraphBubbleUp:
            raise  # ParentCommand: control leaves this graph; nothing is re-entered
        except Exception as exc:
            if is_invalid_resume(exc):
                raise  # the resume fails, nothing is recorded: the question is asked again
            self._take(progress.new_records)
            raise
        except BaseException:
            self._take(progress.new_records)
            raise
        self._take(result.records)
        self._clear_markers()
        self.running = set()
        if state.done_ids() >= {c.id for c in self.calls}:
            return ToolStepResult(batch=self._batch(), state=None)
        return ToolStepResult(batch=None, state=state)

    def answer(self, call: ToolCallBlock, outcome: ToolOutcome, text: str) -> ToolExecution:
        """Answer ``call`` without running it (e.g. a loop-detection nudge)."""
        return self._answer(call, outcome, text)

    def stop(self, reason: str, *, maybe_running: Iterable[str] = ()) -> ToolBatch:
        """End the batch now: real results for finished calls; ``LOST`` for calls that
        may have run (marked side-effecting calls, and reads in ``maybe_running``);
        ``NOT_EXECUTED`` for the rest."""
        maybe = set(maybe_running)
        if not self.state.started:  # give the answers a batch context (events, spans)
            self.state.started = True
            if self.observer.started:
                self.observer.started(self.calls)
        for c in self.calls:
            if c.id in self.state.done_ids():
                continue
            effect = self.executor.toolset.side_effect_of(c.name)
            marker = self.state.inflight.get(c.id)
            if (
                marker is not None
                and marker.status == "running"
                and self.runtime.owns(marker.token)
            ):
                # Issued here and never claimed: it certainly did not start.
                self.runtime.discard(marker.token)
                self._answer(c, ToolOutcome.NOT_EXECUTED, not_executed_text(c, reason))
            elif marker is not None or (
                c.id in maybe and effect is SideEffect.READ and c.invalid_arguments is None
            ):
                self._answer(c, ToolOutcome.LOST, self._lost(c))
            else:
                self._answer(c, ToolOutcome.NOT_EXECUTED, not_executed_text(c, reason))
        self.state.inflight.clear()
        return self._batch()

    # ------------------------------------------------------------------ internals

    async def _ask(
        self,
        needed: list[ApprovalRequest],
        approval: Callable[[Awaitable[Any]], Awaitable[Any]] | None,
    ) -> dict[str, ApprovalDecision]:
        """The decisions for ``needed`` (every request answered: missing → denied)."""
        executor = self.executor
        by_id = {r.call_id: r for r in needed}
        decisions: dict[str, ApprovalDecision] = {}
        missing = "no decision was given"
        if executor.approver is not None:
            asked = executor.approver(list(needed))
            try:
                answer = await (approval(asked) if approval is not None else asked)
            except TimeoutError:
                answer, missing = {}, "no decision within the approval timeout"
            if not isinstance(answer, Mapping):
                raise ApprovalDecisionError(f"the approver's answer is not a mapping: {answer!r}")
            for cid, value in answer.items():
                request = by_id.get(str(cid))
                if request is None:
                    continue
                decision = _callback_decision(str(cid), value, request)
                decisions[request.call_id] = decision
        else:
            payload = {
                "type": APPROVAL_INTERRUPT_TYPE,
                "requests": [r.model_dump(mode="json") for r in needed],
            }
            schema = UnboundApprovalAnswer if executor.allow_unbound_approvals else ApprovalAnswer
            try:
                answer = interrupt(payload, response_schema=schema)
            except GraphInterrupt as pause:
                if self.observer.approval_requested:
                    self.observer.approval_requested(needed, payload)
                if self.observer.paused:
                    self.observer.paused(list(pause.args[0]))
                raise
            for cid, item in answer.items():
                if cid in by_id:
                    decisions[cid] = item.decision()
        for r in needed:
            decisions.setdefault(r.call_id, ApprovalDecision.deny(missing))
        return decisions

    def _recover(self) -> None:
        lost: list[ToolCallBlock] = []
        done = self.state.done_ids()
        for c in self.calls:
            marker = self.state.inflight.get(c.id)
            if (
                marker is not None
                and c.id not in done
                and marker.status == "running"
                and not self.runtime.owns(marker.token)
            ):
                self._answer(c, ToolOutcome.LOST, self._lost(c))
                lost.append(c)
        if lost and self.observer.recovered:
            self.observer.recovered(lost)

    def _segment(self, pending: list[ToolCallBlock]) -> _Segment:
        toolset = self.executor.toolset

        def kind(c: ToolCallBlock) -> tuple[bool, bool]:
            tool = toolset.get(c.name)
            if tool is None:
                return False, True  # fails in the executor without running
            return tool.policy.side_effect is not SideEffect.READ, tool.policy.is_concurrent

        side, concurrent = kind(pending[0])
        calls = [pending[0]]
        if concurrent:
            for c in pending[1:]:
                s, conc = kind(c)
                if s != side or not conc:
                    break
                calls.append(c)
        return _Segment(calls=calls, side_effecting=side)

    def _skip_blocked(self, segment: _Segment) -> bool:
        outcomes = {c.call_id: c.outcome for c in self.state.completed}
        skipped = False
        for c in segment.calls:
            index = self.calls.index(c)
            blocker = stop_on_failure_blocker(self.calls, index, outcomes, self.executor.toolset)
            if blocker is not None:
                self._answer(c, ToolOutcome.SKIPPED, skipped_text(blocker))
                skipped = True
        return skipped

    def _lost(self, call: ToolCallBlock) -> str:
        return lost_text(call.name, self.executor.toolset.side_effect_of(call.name))

    def _answer(self, call: ToolCallBlock, outcome: ToolOutcome, text: str) -> ToolExecution:
        tool = self.executor.toolset.get(call.name)
        record = ToolExecution(
            index=self.calls.index(call),
            call_id=call.id,
            tool=call.name,
            arguments=dict(call.arguments),
            outcome=outcome,
            result=error_result(call, text),
            call_key=self.executor.call_key(call),
            side_effect=tool.policy.side_effect if tool is not None else None,
        )
        self._take([record])
        self.state.inflight.pop(call.id, None)
        return record

    def _take(self, records: Iterable[ToolExecution]) -> None:
        done = self.state.done_ids()
        for r in records:
            if r.resumed or r.call_id in done:
                continue
            self.state.completed.append(r.completed())
            done.add(r.call_id)
            if self.observer.finished:
                self.observer.finished(r)

    def _clear_markers(self) -> None:
        done = self.state.done_ids()
        for cid in [cid for cid in self.state.inflight if cid in done]:
            del self.state.inflight[cid]

    def _batch(self) -> ToolBatch:
        by_id = {c.call_id: c for c in self.state.completed}
        records: list[ToolExecution] = []
        for index, call in enumerate(self.calls):
            done = by_id[call.id]
            tool = self.executor.toolset.get(call.name)
            records.append(
                ToolExecution(
                    index=index,
                    call_id=call.id,
                    tool=call.name,
                    arguments=dict(call.arguments),
                    outcome=ToolOutcome(done.outcome),
                    result=done.result,
                    call_key=done.key,
                    side_effect=tool.policy.side_effect if tool is not None else None,
                    items=tuple(done.items),
                    approval=done.approval,
                    resumed=True,
                )
            )
        return ToolBatch(results=tuple(r.result for r in records), records=tuple(records))


def _callback_decision(call_id: str, value: object, request: ApprovalRequest) -> ApprovalDecision:
    """A callback approver's decision; a bare ``True`` answers this very request, so it
    is bound to the request's arguments."""
    if isinstance(value, bool):
        return request.approve() if value else request.deny()
    try:
        item = UnboundApprovalAnswerItem.model_validate(value)
    except ValueError as exc:
        raise ApprovalDecisionError(
            f"invalid approval decision for call {call_id!r}: {value!r}"
        ) from exc
    decision = item.decision()
    if decision.approved and decision.idempotency_key is None:
        return request.approve(decision.reason)
    return decision


# --------------------------------------------------------------------------- conveniences


async def run_tool_step(
    executor: ToolExecutor,
    calls: Sequence[ToolCallBlock] | Message,
    state: ToolStepState | Mapping[str, Any] | None = None,
    *,
    deps: Deps | None = None,
    runtime: StepRuntime | None = None,
    observer: StepObserver | None = None,
    batch_id: str,
) -> ToolStepResult:
    """One entry of the protocol: ``ToolStep(...).advance()`` (see the module docs)."""
    step = ToolStep(
        executor,
        calls,
        state,
        batch_id=batch_id,
        runtime=runtime,
        observer=observer,
        deps=deps,
    )
    return await step.advance()


def add_tool_step_node(
    builder: Any,
    name: str,
    action: Callable[..., Any],
    *,
    state_key: str,
    then: str,
) -> None:
    """Add a tools node with the only safe wiring: back to itself while ``state_key``
    holds a step state, else to ``then``. ``action`` returns the update (writing the
    ``ToolStepState`` JSON, or None when the batch finished, to ``state_key``). Do not
    add other out-edges from ``name``."""
    builder.add_node(name, action)

    def route(state: Mapping[str, Any]) -> str:
        return name if state.get(state_key) else then

    builder.add_conditional_edges(name, route, [name, then])
