"""``ToolExecutor``: runs one assistant turn's tool calls under policy.

Contract
--------
``await executor.execute(calls)`` returns a :class:`ToolBatch` with **exactly one**
:class:`~kit.llm.types.ToolResultBlock` per call, **in call order**, whatever
happens to the individual calls, so the caller can always append
``batch.message`` and "a turn never ends on unanswered tool calls" holds. Each
call also gets a :class:`ToolExecution` record (tool, arguments, outcome, error
class, duration, items, approval) for the event stream and trajectory evals.
The only ways ``execute`` ends without a batch are: cancellation, a
*control-flow* exception (see "Pausing" below), a missing dependency or a
malformed approval decision (programming errors, raised before any call runs),
:class:`UndeclaredInterruptError`, and the opt-in ``on_internal_error="raise"``.

Inside a LangGraph node, use :func:`kit.tools.step.run_tool_step` rather than
calling ``execute`` directly: it implements approval interrupts, tool interrupts
and resume correctly (see that module for the required graph routing).

Phases of a batch
-----------------
1. **Prepare** (no side effects): look up the tool, reject unparseable
   arguments, validate arguments (published JSON Schema, then Pydantic in JSON
   mode), compute the idempotency key. Failures become ``is_error`` results; the
   function is never called with invalid arguments. Calls found in
   ``completed=`` (results of an earlier attempt of the same batch) are taken
   from there and not run again. Then the injected dependencies of every tool
   about to run are checked; a missing one raises
   :class:`~kit.tools.tool.MissingDependency` before anything runs.
2. **Deduplicate**: identical calls (same tool, same canonical arguments) to an
   *idempotent* tool run once; the copies get the same result content under their
   own ``tool_call_id`` (records carry ``deduplicated_of``; items stay on the
   first record only, so artifacts are not double-counted).
3. **Approve**: all calls whose policy needs approval are collected and decided
   **before any call runs** (see "Approval").
4. **Run**: calls are taken in call order. *Concurrent* calls (``read`` tools by
   default, see :class:`~kit.tools.policy.ToolPolicy`) form groups that run in
   parallel. A *non-concurrent* call (write / spend / irreversible, and any tool
   declared ``interrupts=True``) is a barrier: it starts after everything before
   it has finished, and nothing after it starts until it is done.

   With ``stop_on_failure=True``, once a non-read call (or a call to an unknown
   tool) fails or is denied, later non-read calls of the batch are not run and
   get an ``is_error`` "not executed because an earlier call failed" result
   (outcome ``skipped``); read calls still run, concurrently as usual, but
   non-read calls declared ``concurrent=True`` run one at a time in this mode
   (each must know whether the ones before it failed).

Concurrency cap
---------------
``max_concurrency`` caps the top-level calls running at once **per executor**,
across concurrent batches. A timed-out task that ignores cancellation keeps its
slot until it really finishes, so running top-level tool tasks never exceed the
cap; a call that cannot get a slot within its timeout is reported as
``not_executed`` (it never started). The cap does not cover nested batches (see
below): an abandoned task of a nested batch holds a slot of that batch's own
throw-away cap, not an executor-wide one.

Nesting: a batch started from *inside* a tool of the same executor (an
agent-as-tool sharing the executor) does not compete for the executor-wide
slots, which the outer call already holds (that would deadlock): it runs under
its caller's slot, with its own cap of ``max_concurrency``. So the bound is
``max_concurrency`` top-level calls, each with at most ``max_concurrency`` nested
calls running at once per nested batch. Re-entry is detected with a
``ContextVar``, so it works across tasks.

Error handling (what the model sees / what the caller sees)
-----------------------------------------------------------
=====================  ==========================================  =====================
situation              model gets an ``is_error`` result saying    record ``outcome``
=====================  ==========================================  =====================
unknown tool name      unknown tool + the available names          ``unknown_tool``
no slot in time        could not start, was not run                ``not_executed``
unparseable arguments  arguments were not a JSON object            ``invalid_arguments``
validation failure     each bad field and what is wrong            ``invalid_arguments``
approval denied        not approved (+ the human's reason)         ``denied``
no approver            needs approval, none available (deny)       ``denied``
earlier call failed    not executed (``stop_on_failure`` only)     ``skipped``
``ToolError(msg)``     ``msg`` verbatim                            ``tool_error``
timeout                timed out (side effects: may have happened) ``timeout``
other exception        generic "internal error", **no details**    ``internal_error``
=====================  ==========================================  =====================

Unexpected exceptions are sanitised because their text can leak internals; the
record keeps ``error_type``, ``error_detail`` and the exception object. For a
non-read tool the text adds that its effect may or may not have happened.
``on_internal_error="raise"`` (for tests) re-raises the first such exception
after the batch has finished. A tool that raises ``CancelledError`` although
nobody cancelled it is an internal error of that call. ``KeyboardInterrupt`` and
``SystemExit`` raised in a tool are not caught: asyncio propagates them out of the
event loop (the running batch is cancelled and ``asyncio.run`` re-raises them).
Another ``BaseException`` subclass is an internal error unless listed in
``passthrough=``, in which case it propagates as itself (alone or from a
concurrent group, after the siblings finish).

Items are JSON data
-------------------
``ToolOutput.items`` are converted to JSON data (:func:`kit.tools.tool.to_json_data`:
models and dataclasses become dicts, dates strings, sets sorted lists; NaN and
infinities are rejected) when the tool returns.
Records, :attr:`ToolBatch.items` and :class:`CompletedCall` therefore hold the
same JSON values whether the call ran in this attempt or was resumed from a
checkpoint, and they survive any checkpointer. Re-validate them into your own
types where you consume them (``Artifact.model_validate(item)``). Items that
cannot be converted make the call an internal error (the tool ran, so the text
says its effect may have happened).

Timeouts: each call runs in its own task. At the deadline the task is
cancelled; the executor waits at most ``cancel_grace_s`` more for it to finish
and then abandons it (a tool that swallows cancellation keeps running in the
background, holding its slot, but the batch does not wait for it). Either way
the call is reported as ``timeout``, with "its effect may or may not have
happened" for non-read tools. Cancelling ``execute`` cancels its running calls
and propagates ``CancelledError``.

Start hook
----------
``ToolExecutor(on_call_start=hook)`` (every batch) and/or
``execute(..., on_call_start=hook)`` (that batch only, e.g. per-run events on a
shared executor): ``hook(ToolCallStart)`` (sync or async) is called exactly once
per call that actually starts executing: after validation, approval and slot
acquisition, immediately before the tool's task is created. With both set, the
executor's hook runs first, then the batch's; if the executor's hook raises, the
batch's is not called.
It is not called for calls that are resumed (``completed=``), deduplicated,
pre-failed (unknown tool, invalid arguments), denied, skipped or never given a
slot. Use it to commit an in-flight marker or emit a "call started" event. If a
hook raises, **that call does not start** (its slot is released) and the
exception propagates out of ``execute`` unchanged, after concurrently running
siblings have finished; later calls do not start, and their records (like the
call's own) are absent: what finished is in ``progress``.

Pausing: control-flow exceptions and resume
-------------------------------------------
LangGraph pauses and hands off by raising exceptions (``GraphBubbleUp``:
``GraphInterrupt`` from ``interrupt()``, ``ParentCommand`` from
``Command(graph=Command.PARENT)``). Raised inside a tool, they propagate out of
``execute`` **untouched** (so do the types in ``passthrough=``). Concurrent
siblings of that call are allowed to finish first; later calls do not start.

A tool that may call ``interrupt()`` must be declared ``interrupts=True``: it then
never runs concurrently, so resume values are paired with the right
``interrupt()`` call (LangGraph pairs them by the order they are reached in the
node). Its body re-runs from the top on every resume, and an empty-dict resume
value re-asks: see :attr:`kit.tools.policy.ToolPolicy.interrupts`. An interrupt
raised by an undeclared tool while concurrent siblings ran raises
:class:`UndeclaredInterruptError` instead of pausing.

On resume LangGraph re-runs the node from the top, so calls that finished
before the pause would run again. ``execute(completed=..., progress=...)`` is the
mechanism against that: :class:`BatchProgress` collects records (and the
approval decisions taken) as calls finish, so they survive the exception; hand
them back as ``completed=`` / ``decisions=`` and those calls are reused, not
re-run. :func:`kit.tools.step.run_tool_step` packages the whole protocol.
A completed call is matched by call id **and** call key
(:meth:`ToolExecutor.call_key`: the idempotency key, or a hash of the raw call for
calls that never validated), so a result can't be applied to a different call
that reuses the id. Reused records are flagged
``resumed=True`` and are not reported to the observer again: the observer sees
each record once across pause and resume.

Guarantee: **at-least-once** across a process crash, **once** across a pause.
Within a live process (pauses, approvals, re-entry with ``completed=``) no call
runs twice. But if the process dies after a tool's side effect and before the
node's progress is checkpointed, the call runs again on recovery. Both runs see
the same :attr:`ToolCallContext.idempotency_key`; ``spend`` and
``irreversible`` tools must pass it to the provider (an idempotency header) or
to the job table (planned: ``key = hash of the canonical request``) so the
repeat is deduplicated there.

Approval
--------
Approval is decided up front, for the whole batch, before any call runs:

* **Callback**: ``ToolExecutor(..., approver=fn)``; ``fn`` receives the list of
  :class:`ApprovalRequest` and returns ``{call_id: decision}``.
* **Pause / resume** (LangGraph ``interrupt()``): :func:`kit.tools.step.run_tool_step`
  asks with an interrupt and persists the answers. By hand::

      pending = executor.approvals_needed(calls)            # pure, nothing runs
      decisions = interrupt([r.model_dump(mode="json") for r in pending]) if pending else {}
      batch = await executor.execute(calls, decisions=decisions)

  Exceptions from the approver are never caught, so an approval pause happens
  before any call of the batch has run.

A decision is an :class:`ApprovalDecision`, a ``bool`` (an unbound decision), or
the decision's dict form (``{"approved": true, "reason": ..., "idempotency_key": ...}``;
``approved`` must be a real boolean). The dict may also carry the request's own
fields (a UI echoing ``{**request, "approved": true}``): ``call_id`` must then
match, the other request fields are ignored. Anything else raises
:class:`ApprovalDecisionError` naming the call, before any call runs.
Decisions are matched by call id **and** arguments: an approval must carry the
request's ``idempotency_key`` (build it with :meth:`ApprovalRequest.approve`,
or echo the key from the interrupt payload), and applies only to a call with
those exact canonical arguments. An approval for different arguments (e.g. a
stored approval meeting a later call that reuses the id) or without a key is
ignored. Denials need no key (denying is always safe).
``allow_unbound_approvals=True`` accepts unbound approvals, keyed by call id only
(the ``True`` shorthand), for callers that pair decisions with requests
themselves. ``decisions=`` take precedence over the approver. Approval-needing
calls left without an applicable decision are **denied** (default deny), and the
record's ``approval.reason`` says why. The decisions applied in a batch are
recorded, bound to their call's key, in :attr:`BatchProgress.decisions`.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from typing import Any, Literal

from langgraph.errors import GraphBubbleUp, GraphInterrupt, is_invalid_resume
from pydantic import BaseModel, ConfigDict, StrictBool, ValidationError

from kit.llm.types import Message, TextBlock, ToolCallBlock, ToolResultBlock, dumps_json
from kit.tools.outcomes import ToolOutcome, skipped_text, stop_on_failure_blocker
from kit.tools.policy import SideEffect
from kit.tools.result import ToolError, ToolOutput
from kit.tools.tool import Deps, Tool, ToolArgumentError, ToolCallContext, to_json_data
from kit.tools.toolset import Toolset

__all__ = [
    "ApprovalDecision",
    "ApprovalDecisionError",
    "ApprovalRequest",
    "Approver",
    "BatchProgress",
    "CallStartHook",
    "CompletedCall",
    "DecisionLike",
    "ToolBatch",
    "ToolCallStart",
    "ToolExecution",
    "ToolExecutor",
    "ToolObserver",
    "ToolOutcome",
    "UndeclaredInterruptError",
]


class ApprovalDecision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    approved: StrictBool
    reason: str | None = None
    """Optional explanation; for a denial it is passed on to the model."""
    idempotency_key: str | None = None
    """If set, the decision applies only to a call with these exact (canonical) arguments."""

    @classmethod
    def approve(cls, reason: str | None = None) -> ApprovalDecision:
        return cls(approved=True, reason=reason)

    @classmethod
    def deny(cls, reason: str | None = None) -> ApprovalDecision:
        return cls(approved=False, reason=reason)


class ApprovalRequest(BaseModel):
    """One call awaiting a human decision (JSON-serialisable, e.g. an interrupt payload)."""

    model_config = ConfigDict(frozen=True)

    call_id: str
    tool: str
    arguments: dict[str, Any]
    """Validated, canonical arguments (defaults filled in)."""
    side_effect: SideEffect
    idempotency_key: str
    description: str = ""
    """The tool's description, for the approval UI."""

    def approve(self, reason: str | None = None) -> ApprovalDecision:
        """A decision bound to this request's arguments."""
        return ApprovalDecision(approved=True, reason=reason, idempotency_key=self.idempotency_key)

    def deny(self, reason: str | None = None) -> ApprovalDecision:
        return ApprovalDecision(approved=False, reason=reason, idempotency_key=self.idempotency_key)


class ApprovalDecisionError(TypeError):
    """An approver or ``decisions=`` supplied something that is not a valid decision.
    Raised before any call of the batch runs (fail closed)."""


class UndeclaredInterruptError(RuntimeError):
    """A tool not declared ``interrupts=True`` called ``interrupt()`` while other calls
    of its batch ran concurrently: resume values could be paired with the wrong call,
    so the executor refuses to pause. Declare the tool with ``@tool(interrupts=True)``."""


DecisionLike = ApprovalDecision | bool | Mapping[str, Any]
"""A decision as given by an approver / resume value: a model, a bool, or its dict form."""

Approver = Callable[[list[ApprovalRequest]], Awaitable[Mapping[str, DecisionLike]]]
"""Async callback deciding a batch of approval requests: ``{call_id: decision}``."""


class CompletedCall(BaseModel):
    """A finished call of an earlier attempt of a batch, persisted across a pause.

    JSON-serialisable (``items`` are JSON data, see "Items are JSON data").
    """

    call_id: str
    key: str
    """The call key: idempotency key, or ``raw:<hash>`` for calls that never validated."""
    outcome: ToolOutcome
    result: ToolResultBlock
    items: list[Any] = []
    approval: ApprovalDecision | None = None


@dataclass(frozen=True)
class ToolExecution:
    """What happened to one tool call (for events, logs, trajectory evals)."""

    index: int
    """Position of the call in the assistant message."""
    call_id: str
    tool: str
    arguments: dict[str, Any]
    """Arguments as the model sent them."""
    outcome: ToolOutcome
    result: ToolResultBlock
    call_key: str = ""
    """Idempotency key, or ``raw:<hash>`` of the call if it never validated."""
    canonical_arguments: dict[str, Any] | None = None
    """Validated arguments with defaults (None if validation did not happen / failed)."""
    idempotency_key: str | None = None
    side_effect: SideEffect | None = None
    items: tuple[Any, ...] = ()
    """Application items as JSON data (the same before and after a resume)."""
    duration_ms: float = 0.0
    error_type: str | None = None
    """Class name of the error (``ToolArgumentError``, ``ToolError``, ``TimeoutError``, ...)."""
    error_detail: str | None = None
    """Internal error text for logs. **Never sent to the model.**"""
    approval: ApprovalDecision | None = None
    """The decision, for calls that needed approval."""
    deduplicated_of: str | None = None
    """``call_id`` of the identical call whose execution this one reused."""
    resumed: bool = False
    """Taken from ``completed=`` (an earlier attempt), not run in this one."""
    exception: BaseException | None = field(default=None, repr=False, compare=False)

    @property
    def ok(self) -> bool:
        return self.outcome is ToolOutcome.OK

    def completed(self) -> CompletedCall:
        return CompletedCall(
            call_id=self.call_id,
            key=self.call_key,
            outcome=self.outcome,
            result=self.result,
            items=list(self.items),
            approval=self.approval,
        )


class BatchProgress:
    """Collects records as calls finish, and the approval decisions applied, so they
    survive an exception out of ``execute`` (see "Pausing" in the module docstring)."""

    def __init__(self) -> None:
        self.records: list[ToolExecution] = []
        self.decisions: dict[str, ApprovalDecision] = {}
        """Decisions applied in this attempt, by call id, each bound to its call's
        idempotency key: pass them back as ``decisions=`` so nobody is asked twice."""

    @property
    def new_records(self) -> list[ToolExecution]:
        """Records produced by this attempt (not taken from ``completed=``)."""
        return [r for r in self.records if not r.resumed]

    @property
    def completed(self) -> list[CompletedCall]:
        """Everything finished so far (resumed included): persist this before pausing."""
        return [r.completed() for r in sorted(self.records, key=lambda r: r.index)]


@dataclass(frozen=True)
class ToolBatch:
    """Results of one :meth:`ToolExecutor.execute`: one result and one record per call."""

    results: tuple[ToolResultBlock, ...]
    records: tuple[ToolExecution, ...]

    @property
    def message(self) -> Message | None:
        """The tool-role message answering the calls (append it to the history); None for
        an empty batch (a tool message needs at least one result)."""
        return Message.tool(*self.results) if self.results else None

    @property
    def items(self) -> list[Any]:
        """All application items, in call order."""
        return [item for r in self.records for item in r.items]

    @property
    def failed(self) -> list[ToolExecution]:
        return [r for r in self.records if not r.ok]

    @property
    def completed(self) -> list[CompletedCall]:
        return [r.completed() for r in self.records]


ToolObserver = Callable[[ToolExecution], Awaitable[None] | None]
"""Called with each record as soon as it is final (sync or async), once per record."""


@dataclass(frozen=True)
class ToolCallStart:
    """A call about to start executing (see "Start hook" in the module docstring)."""

    index: int
    """Position of the call in the assistant message."""
    call_id: str
    tool: str
    call_key: str
    """:meth:`ToolExecutor.call_key` of the call (here always the idempotency key)."""
    idempotency_key: str
    side_effect: SideEffect
    arguments: dict[str, Any]
    """Validated, canonical arguments."""


CallStartHook = Callable[[ToolCallStart], Awaitable[None] | None]
"""Called once right before a call starts; raising prevents the start."""


# --------------------------------------------------------------------------- internals


@dataclass
class _Call:
    index: int
    call: ToolCallBlock
    tool: Tool | None = None
    validated: BaseModel | None = None
    canonical: dict[str, Any] | None = None
    key: str | None = None
    call_key: str = ""
    dup_of: _Call | None = None
    arg_error: ToolArgumentError | None = None
    approval: ApprovalDecision | None = None
    record: ToolExecution | None = None

    @property
    def pending(self) -> bool:
        return self.record is None and self.dup_of is None

    @property
    def side_effecting(self) -> bool:
        return self.tool is None or self.tool.policy.side_effect is not SideEffect.READ


@dataclass
class _BatchState:
    progress: BatchProgress
    semaphore: asyncio.Semaphore
    start_hooks: tuple[CallStartHook, ...] = ()
    observer_errors: list[BaseException] = field(default_factory=lambda: [])


_HOLDING: ContextVar[frozenset[int]] = ContextVar("kit_tools_holding", default=frozenset())
"""ids of the executors whose slot the current context (a running tool) holds."""


def _raw_key(call: ToolCallBlock) -> str:
    payload = dumps_json(
        {"args": call.arguments, "invalid": call.invalid_arguments, "tool": call.name}
    )
    return "raw:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


_REQUEST_ONLY_FIELDS = ("tool", "arguments", "side_effect", "description")


def _normalise_decision(call_id: str, value: object) -> ApprovalDecision:
    if isinstance(value, ApprovalDecision):
        return value
    if isinstance(value, bool):
        return ApprovalDecision(approved=value)
    if isinstance(value, Mapping):
        data = {str(k): v for k, v in value.items()}
        echoed = data.pop("call_id", call_id)
        if echoed != call_id:
            raise ApprovalDecisionError(
                f"invalid approval decision for call {call_id!r}: it echoes call_id {echoed!r}"
            )
        # A UI may echo the whole request back with "approved" added: its other fields
        # are ignored (the binding is the idempotency_key, checked against the call).
        for name in _REQUEST_ONLY_FIELDS:
            data.pop(name, None)
        try:
            return ApprovalDecision.model_validate(data)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or '<decision>'}: {e['msg']}"
                for e in exc.errors(include_url=False)
            )
            raise ApprovalDecisionError(
                f"invalid approval decision for call {call_id!r}: {value!r} ({problems})"
            ) from None
    raise ApprovalDecisionError(
        f"invalid approval decision for call {call_id!r}: {value!r} (expected an "
        "ApprovalDecision, a bool, or a mapping like {'approved': True, 'reason': ...})"
    )


def _decisions(decisions: Mapping[str, DecisionLike] | None) -> dict[str, ApprovalDecision]:
    return {
        str(k): _normalise_decision(str(k), v)
        for k, v in _decision_map("decisions", decisions or {}).items()
    }


def _decision_map(source: str, value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ApprovalDecisionError(
            f"{source} must be a mapping of call id to decision, got {value!r}"
        )
    return value


class ToolExecutor:
    """Runs tool calls from one toolset under policy. See the module docstring."""

    def __init__(
        self,
        toolset: Toolset,
        *,
        deps: Deps | None = None,
        approver: Approver | None = None,
        max_concurrency: int = 8,
        default_timeout_s: float | None = 60.0,
        cancel_grace_s: float = 1.0,
        on_internal_error: Literal["return", "raise"] = "return",
        observer: ToolObserver | None = None,
        passthrough: tuple[type[BaseException], ...] = (),
        stop_on_failure: bool = False,
        allow_unbound_approvals: bool = False,
        on_call_start: CallStartHook | None = None,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        if cancel_grace_s < 0:
            raise ValueError("cancel_grace_s must be >= 0")
        self.toolset = toolset
        self.deps = deps or Deps()
        self.approver = approver
        self.max_concurrency = max_concurrency
        self.default_timeout_s = default_timeout_s
        self.cancel_grace_s = cancel_grace_s
        self.on_internal_error = on_internal_error
        self.observer = observer
        self.passthrough: tuple[type[BaseException], ...] = (GraphBubbleUp, *passthrough)
        self.stop_on_failure = stop_on_failure
        self.allow_unbound_approvals = allow_unbound_approvals
        self.on_call_start = on_call_start
        self._semaphore: asyncio.Semaphore | None = None
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None

    # ------------------------------------------------------------------ public API

    def approvals_needed(
        self,
        calls: Sequence[ToolCallBlock] | Message,
        *,
        completed: Iterable[CompletedCall] = (),
        decisions: Mapping[str, DecisionLike] | None = None,
    ) -> list[ApprovalRequest]:
        """The approval requests ``execute`` would make for ``calls`` (pure; runs nothing).

        Calls that fail validation, unknown tools, in-batch duplicates of an
        idempotent call, calls found in ``completed`` and calls that already have an
        applicable decision in ``decisions`` are not included.
        """
        prepared = self._prepare(_calls(calls), completed)
        given = _decisions(decisions)
        return [
            self._request(c)
            for c in prepared
            if c.pending
            and self._needs_approval(c)
            and not (c.call.id in given and self._rejection(given[c.call.id], c) is None)
        ]

    async def execute(
        self,
        calls: Sequence[ToolCallBlock] | Message,
        *,
        deps: Deps | None = None,
        decisions: Mapping[str, DecisionLike] | None = None,
        completed: Iterable[CompletedCall] = (),
        progress: BatchProgress | None = None,
        on_call_start: CallStartHook | None = None,
    ) -> ToolBatch:
        """Run ``calls`` (or an assistant message's calls); one result per call, in order.

        ``on_call_start`` is a start hook for this batch only (see "Start hook"); it is
        called after the executor's own ``on_call_start``, if both are set.
        """
        merged = self.deps.merged(deps)
        nested = id(self) in _HOLDING.get()
        state = _BatchState(
            progress=progress if progress is not None else BatchProgress(),
            # Nested batch (started by one of our own running tools): it runs under the
            # caller's slot with its own cap, instead of waiting for executor-wide slots
            # the caller is holding (a deadlock).
            semaphore=asyncio.Semaphore(self.max_concurrency) if nested else self._sem(),
            start_hooks=tuple(h for h in (self.on_call_start, on_call_start) if h is not None),
        )
        prepared = self._prepare(_calls(calls), completed)
        for c in prepared:
            if c.pending and c.tool is not None:
                c.tool.check_deps(merged)
        given = _decisions(decisions)

        await self._approve(prepared, given, state.progress)

        # Records known before running (pre-failed, denied, resumed) are reported only
        # now, after the approval step (which may pause), so a pause+resume reports
        # each record once.
        for c in prepared:
            if c.record is not None:
                await self._finish(c, c.record, state)

        await self._run(prepared, merged, state)

        for c in prepared:
            if c.dup_of is not None:
                await self._finish(c, self._duplicate_record(c), state)

        records = tuple(c.record for c in prepared if c.record is not None)
        assert len(records) == len(prepared)
        if self.on_internal_error == "raise":
            for r in records:
                if r.outcome is ToolOutcome.INTERNAL_ERROR and r.exception is not None:
                    raise r.exception
        if state.observer_errors:
            raise state.observer_errors[0]
        return ToolBatch(results=tuple(r.result for r in records), records=records)

    # ------------------------------------------------------------------ phase 1: prepare

    def _analyse(self, index: int, call: ToolCallBlock) -> _Call:
        """Look up, validate and key one call (pure)."""
        c = _Call(index=index, call=call, call_key=_raw_key(call))
        tool = c.tool = self.toolset.get(call.name)
        if tool is None or call.invalid_arguments is not None:
            return c
        try:
            validated = tool.validate(call.arguments)
        except ToolArgumentError as exc:
            c.arg_error = exc
            return c
        try:
            canonical = tool.canonical_args(validated)
            key = tool.idempotency_key(validated)
        except Exception as exc:  # noqa: BLE001 - e.g. decimal.Overflow on model input
            c.arg_error = ToolArgumentError(
                tool.name,
                [
                    "<arguments>: a value is outside the supported range or cannot be "
                    f"processed ({type(exc).__name__}); use different values"
                ],
            )
            return c
        c.validated, c.canonical, c.key, c.call_key = validated, canonical, key, key
        return c

    def call_key(self, call: ToolCallBlock) -> str:
        """The key the resume protocol matches a call on (with its id): the call's
        idempotency key if its arguments validate, else ``raw:<sha256>`` of the raw call
        (tool name, arguments, invalid-argument text). Pure; never raises."""
        return self._analyse(0, call).call_key

    def _prepare(
        self, calls: list[ToolCallBlock], completed: Iterable[CompletedCall]
    ) -> list[_Call]:
        done = {(c.call_id, c.key): c for c in completed}
        prepared: list[_Call] = []
        primaries: dict[tuple[str, str], _Call] = {}
        for index, call in enumerate(calls):
            c = self._analyse(index, call)
            prepared.append(c)
            tool, arg_error = c.tool, c.arg_error
            previous = done.get((call.id, c.call_key))
            if previous is not None:
                c.record = self._resumed_record(c, previous)
            elif tool is None:
                available = ", ".join(self.toolset.names) or "none"
                c.record = self._fail(
                    c,
                    ToolOutcome.UNKNOWN_TOOL,
                    f"Unknown tool {call.name!r}. Available tools: {available}.",
                    error_type="UnknownTool",
                )
                continue
            elif call.invalid_arguments is not None:
                snippet = call.invalid_arguments[:200]
                c.record = self._fail(
                    c,
                    ToolOutcome.INVALID_ARGUMENTS,
                    f"The arguments for tool {call.name!r} were not a valid JSON object "
                    f"(received: {snippet!r}). The tool was not run. Call it again with a "
                    "JSON object matching its schema.",
                    error_type="InvalidJSON",
                )
                continue
            elif arg_error is not None:
                c.record = self._fail(
                    c,
                    ToolOutcome.INVALID_ARGUMENTS,
                    str(arg_error),
                    error_type="ToolArgumentError",
                    exception=arg_error,
                )
                continue
            if tool is not None and tool.policy.is_idempotent and c.key is not None:
                # Resumed calls register too, so their in-batch duplicates reuse them.
                first = primaries.setdefault((tool.name, c.key), c)
                if first is not c and c.record is None:
                    c.dup_of = first
        return prepared

    # ------------------------------------------------------------------ phase 3: approve

    def _needs_approval(self, c: _Call) -> bool:
        return c.tool is not None and c.tool.policy.requires_approval

    def _request(self, c: _Call) -> ApprovalRequest:
        assert c.tool is not None
        assert c.canonical is not None
        assert c.key is not None
        return ApprovalRequest(
            call_id=c.call.id,
            tool=c.tool.name,
            arguments=c.canonical,
            side_effect=c.tool.policy.side_effect,
            idempotency_key=c.key,
            description=c.tool.description,
        )

    def _rejection(self, decision: ApprovalDecision, c: _Call) -> str | None:
        """Why ``decision`` does not apply to ``c`` (None: it applies)."""
        if decision.idempotency_key is not None:
            if decision.idempotency_key != c.key:
                return "the decision was for different arguments"
            return None
        if decision.approved and not self.allow_unbound_approvals:
            return "the approval was not bound to these arguments (no idempotency_key)"
        return None  # an unbound denial is always honoured

    async def _approve(
        self,
        prepared: list[_Call],
        given: dict[str, ApprovalDecision],
        progress: BatchProgress,
    ) -> None:
        waiting = [c for c in prepared if c.pending and self._needs_approval(c)]
        if not waiting:
            return
        decided: dict[int, ApprovalDecision] = {}
        rejected: dict[int, str] = {}
        ask: list[_Call] = []
        for c in waiting:
            d = given.get(c.call.id)
            why = self._rejection(d, c) if d is not None else None
            if d is not None and why is None:
                decided[c.index] = d
                continue
            if why is not None:
                rejected[c.index] = why
            ask.append(c)
        if ask and self.approver is not None:
            answered = _decision_map(
                "the approver's answer", await self.approver([self._request(c) for c in ask])
            )
            for c in ask:
                if c.call.id in answered:
                    d = _normalise_decision(c.call.id, answered[c.call.id])
                    why = self._rejection(d, c)
                    if why is None:
                        decided[c.index] = d
                        rejected.pop(c.index, None)
                    else:
                        rejected[c.index] = why
        for c in waiting:
            decision = decided.get(c.index)
            if decision is None:
                if c.index in rejected:
                    reason = rejected[c.index]
                elif self.approver is None:
                    reason = "no approver configured"
                else:
                    reason = "no decision"
                decision = ApprovalDecision.deny(reason)
                text = (
                    f"The call to {c.call.name!r} requires approval and none was given for "
                    "these arguments, so it was not run."
                )
            else:
                text = f"The user did not approve this call to {c.call.name!r}, so it was not run."
                if decision.reason:
                    text += f" Reason: {decision.reason}"
            if decision.idempotency_key is None and c.key is not None:
                decision = decision.model_copy(update={"idempotency_key": c.key})
            c.approval = decision
            progress.decisions[c.call.id] = decision
            if not decision.approved:
                c.record = self._fail(c, ToolOutcome.DENIED, text, error_type="ApprovalDenied")

    # ------------------------------------------------------------------ phase 4: run

    def _sem(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not loop:
            self._semaphore = asyncio.Semaphore(self.max_concurrency)
            self._semaphore_loop = loop
        return self._semaphore

    def _blocker(self, c: _Call, prepared: list[_Call]) -> _Call | None:
        """With ``stop_on_failure``: the earlier failed/denied side-effecting call, if any."""
        if not self.stop_on_failure:
            return None
        outcomes = {p.call.id: p.record.outcome for p in prepared[: c.index] if p.record}
        calls = [p.call for p in prepared[: c.index + 1]]
        blocker = stop_on_failure_blocker(calls, c.index, outcomes, self.toolset)
        return None if blocker is None else next(p for p in prepared if p.call is blocker)

    async def _run(self, prepared: list[_Call], deps: Deps, state: _BatchState) -> None:
        group: list[_Call] = []
        for c in prepared:
            if not c.pending:
                continue
            assert c.tool is not None
            if c.tool.policy.is_concurrent and not (self.stop_on_failure and c.side_effecting):
                group.append(c)
                continue
            await self._run_group(group, deps, state)
            group = []
            blocker = self._blocker(c, prepared)
            if blocker is not None:
                await self._finish(c, self._skipped(c, blocker), state)
                continue
            await self._run_one(c, deps, state)
        await self._run_group(group, deps, state)

    async def _run_group(self, group: list[_Call], deps: Deps, state: _BatchState) -> None:
        if not group:
            return
        if len(group) == 1:
            await self._run_one(group[0], deps, state)
            return
        paused: list[tuple[_Call, BaseException]] = []

        # Passthrough types may derive from BaseException; catching them here (as well as
        # start-hook failures) lets siblings finish, then the exception is re-raised as
        # itself instead of escaping the task group as a BaseExceptionGroup.
        catch = (Exception, *self.passthrough)

        async def guarded(c: _Call) -> None:
            try:
                await self._run_one(c, deps, state)
            except catch as exc:
                paused.append((c, exc))

        async with asyncio.TaskGroup() as tg:
            for c in group:
                tg.create_task(guarded(c))
        if not paused:
            return
        c, exc = min(paused, key=lambda p: p[0].index)
        undeclared = [p for p, e in paused if isinstance(e, GraphInterrupt) and not _interrupts(p)]
        if undeclared:
            names = sorted({p.call.name for p in undeclared})
            raise UndeclaredInterruptError(
                f"tool(s) {names} called interrupt() while other calls of the batch ran "
                "concurrently; resume values could reach the wrong call. Declare them "
                "with @tool(interrupts=True)."
            ) from exc
        raise exc

    async def _acquire(self, semaphore: asyncio.Semaphore, limit_s: float | None) -> bool:
        """Take a slot within ``limit_s`` seconds (False if the executor stayed full)."""
        try:
            async with asyncio.timeout(limit_s):
                await semaphore.acquire()
        except TimeoutError:
            return False
        return True

    async def _run_one(self, c: _Call, deps: Deps, state: _BatchState) -> None:
        tool, validated = c.tool, c.validated
        assert tool is not None
        assert validated is not None
        policy = tool.policy
        timeout = policy.timeout_s if policy.timeout_s is not None else self.default_timeout_s
        context = ToolCallContext(
            call_id=c.call.id,
            tool_name=tool.name,
            idempotency_key=c.key,
            side_effect=policy.side_effect,
        )
        semaphore = state.semaphore
        if not await self._acquire(semaphore, timeout):
            text = (
                f"Tool {tool.name!r} could not start within {timeout:g}s: all "
                f"{self.max_concurrency} tool slots stayed busy. It was not run."
            )
            await self._finish(
                c, self._fail(c, ToolOutcome.NOT_EXECUTED, text, error_type="SlotTimeout"), state
            )
            return
        released = False

        def release() -> None:
            nonlocal released
            if not released:
                released = True
                semaphore.release()

        if state.start_hooks:
            assert c.key is not None
            assert c.canonical is not None
            start = ToolCallStart(
                index=c.index,
                call_id=c.call.id,
                tool=tool.name,
                call_key=c.call_key,
                idempotency_key=c.key,
                side_effect=policy.side_effect,
                arguments=c.canonical,
            )
            try:
                for hook in state.start_hooks:  # executor-level first, then the batch's
                    hooked = hook(start)
                    if inspect.isawaitable(hooked):
                        await hooked
            except BaseException:
                release()  # the call does not start
                raise
        started = time.perf_counter()
        # The tool's task records that it holds one of our slots, so a batch it starts on
        # this executor knows it is nested (see "Concurrency cap").
        ctx = copy_context()
        ctx.run(_HOLDING.set, _HOLDING.get() | {id(self)})
        task = asyncio.create_task(
            tool.run_validated(validated, deps=deps, context=context), context=ctx
        )
        try:
            try:
                done, _ = await asyncio.wait({task}, timeout=timeout)
            except asyncio.CancelledError:
                task.cancel()
                await self._settle(task, release)
                raise
            timed_out = not done
            if timed_out:
                task.cancel()
                await self._settle(task, release)
        finally:
            if task.done():
                release()
        duration_ms = (time.perf_counter() - started) * 1000

        if timed_out:
            assert timeout is not None
            text = f"Tool {tool.name!r} timed out after {timeout:g}s."
            if policy.side_effect is not SideEffect.READ:
                text += " Its effect may or may not have happened; check before retrying."
            record = self._fail(
                c, ToolOutcome.TIMEOUT, text, error_type="TimeoutError", duration_ms=duration_ms
            )
        elif task.cancelled():
            record = self._internal(c, asyncio.CancelledError(), duration_ms)
        else:
            exc = task.exception()
            if exc is None:
                output: ToolOutput = task.result()
                try:
                    items = tuple(to_json_data(list(output.items)))
                except Exception as err:  # noqa: BLE001 - reported as this call's error
                    record = self._internal(
                        c,
                        err,
                        duration_ms,
                        detail=f"items are not JSON-serialisable: {err}",
                    )
                else:
                    record = self._record(
                        c,
                        ToolOutcome.OK,
                        ToolResultBlock(
                            tool_call_id=c.call.id, name=c.call.name, content=output.blocks
                        ),
                        items=items,
                        duration_ms=duration_ms,
                    )
            elif isinstance(exc, self.passthrough) or is_invalid_resume(exc):
                # an invalid resume value for the tool's interrupt(): LangGraph's contract
                # is that the resume fails and nothing is saved, so the question is re-asked
                raise exc
            elif isinstance(exc, ToolError):
                record = self._fail(
                    c,
                    ToolOutcome.TOOL_ERROR,
                    exc.message,
                    error_type="ToolError",
                    exception=exc,
                    duration_ms=duration_ms,
                )
            else:
                record = self._internal(c, exc, duration_ms)
        await self._finish(c, record, state)

    async def _settle(self, task: asyncio.Task[Any], release: Callable[[], None]) -> None:
        """Give a cancelled task ``cancel_grace_s`` to finish; then abandon it. An abandoned
        task keeps its slot until it really ends (``release`` runs then)."""
        done, _ = await asyncio.wait({task}, timeout=self.cancel_grace_s)
        if done:
            if not task.cancelled():
                task.exception()  # retrieved, so asyncio does not log it
        else:
            task.add_done_callback(lambda t: (_consume(t), release()))

    # ------------------------------------------------------------------ records

    async def _finish(self, c: _Call, record: ToolExecution, state: _BatchState) -> None:
        c.record = record
        state.progress.records.append(record)
        if record.resumed or self.observer is None:
            return
        try:
            result = self.observer(record)
            if inspect.isawaitable(result):
                await result
        except Exception as exc:  # noqa: BLE001 - re-raised after the batch completes
            state.observer_errors.append(exc)

    def _record(
        self,
        c: _Call,
        outcome: ToolOutcome,
        result: ToolResultBlock,
        *,
        items: tuple[Any, ...] = (),
        duration_ms: float = 0.0,
        error_type: str | None = None,
        error_detail: str | None = None,
        exception: BaseException | None = None,
    ) -> ToolExecution:
        return ToolExecution(
            index=c.index,
            call_id=c.call.id,
            tool=c.call.name,
            arguments=dict(c.call.arguments),
            outcome=outcome,
            result=result,
            call_key=c.call_key,
            canonical_arguments=c.canonical,
            idempotency_key=c.key,
            side_effect=c.tool.policy.side_effect if c.tool else None,
            items=items,
            duration_ms=duration_ms,
            error_type=error_type,
            error_detail=error_detail,
            approval=c.approval,
            exception=exception,
        )

    def _fail(
        self,
        c: _Call,
        outcome: ToolOutcome,
        text: str,
        *,
        error_type: str,
        error_detail: str | None = None,
        exception: BaseException | None = None,
        duration_ms: float = 0.0,
    ) -> ToolExecution:
        result = ToolResultBlock(
            tool_call_id=c.call.id,
            name=c.call.name,
            content=[TextBlock(text=text)],
            is_error=True,
        )
        return self._record(
            c,
            outcome,
            result,
            duration_ms=duration_ms,
            error_type=error_type,
            error_detail=error_detail if error_detail is not None else text,
            exception=exception,
        )

    def _internal(
        self, c: _Call, exc: BaseException, duration_ms: float, *, detail: str | None = None
    ) -> ToolExecution:
        assert c.tool is not None
        text = f"Tool {c.tool.name!r} failed with an internal error. No details are available."
        if c.tool.policy.side_effect is not SideEffect.READ:
            text += " Its effect may or may not have happened; check before retrying."
        return self._fail(
            c,
            ToolOutcome.INTERNAL_ERROR,
            text,
            error_type=type(exc).__name__,
            error_detail=detail or str(exc) or type(exc).__name__,
            exception=exc,
            duration_ms=duration_ms,
        )

    def _skipped(self, c: _Call, blocker: _Call) -> ToolExecution:
        return self._fail(c, ToolOutcome.SKIPPED, skipped_text(blocker.call), error_type="Skipped")

    def _resumed_record(self, c: _Call, previous: CompletedCall) -> ToolExecution:
        return ToolExecution(
            index=c.index,
            call_id=c.call.id,
            tool=c.call.name,
            arguments=dict(c.call.arguments),
            outcome=previous.outcome,
            result=previous.result,
            call_key=c.call_key,
            canonical_arguments=c.canonical,
            idempotency_key=c.key,
            side_effect=c.tool.policy.side_effect if c.tool else None,
            items=tuple(previous.items),
            approval=previous.approval,
            resumed=True,
        )

    def _duplicate_record(self, c: _Call) -> ToolExecution:
        primary = c.dup_of
        assert primary is not None
        assert primary.record is not None
        src = primary.record
        result = src.result.model_copy(update={"tool_call_id": c.call.id, "name": c.call.name})
        return ToolExecution(
            index=c.index,
            call_id=c.call.id,
            tool=c.call.name,
            arguments=dict(c.call.arguments),
            outcome=src.outcome,
            result=result,
            call_key=c.call_key,
            canonical_arguments=c.canonical,
            idempotency_key=c.key,
            side_effect=src.side_effect,
            items=(),
            duration_ms=0.0,
            error_type=src.error_type,
            error_detail=src.error_detail,
            approval=src.approval,
            deduplicated_of=primary.call.id,
        )


def _consume(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        task.exception()


def _interrupts(c: _Call) -> bool:
    return c.tool is not None and c.tool.policy.interrupts


def _calls(calls: Sequence[ToolCallBlock] | Message) -> list[ToolCallBlock]:
    return list(calls.tool_calls) if isinstance(calls, Message) else list(calls)
