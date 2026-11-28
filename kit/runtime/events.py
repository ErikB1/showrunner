"""Typed event stream: one source for the UI, logs, traces and evals.

Every event is a frozen Pydantic model (``model_dump(mode="json")`` for the wire) with a
common envelope:

==================  ==================================================================
``run_id``          the ledger's run label (a pipeline run; nested agents share it)
``invocation_id``   one agent run (a ``run()`` / ``stream()`` call, or one entry of the
                    graph with new input); unique
``root_invocation_id`` / ``parent_invocation_id``
                    the outermost agent run, and the agent run whose tool started this
                    one (None at the root)
``agent`` / ``stage``  labels
``seq``             per invocation, 0, 1, 2, ... (see "Delivery guarantees")
``span_id`` / ``parent_span_id``
                    a tree: run span ``<inv>`` → ``<inv>/<turn>/model`` and
                    ``<inv>/<turn>/tools`` → ``<inv>/<turn>/tools/<call_id>``; a nested
                    agent's run span has the parent's tools span as its parent
``at``              wall-clock time (UTC, from the agent's injectable clock)
==================  ==================================================================

What goes where
---------------
Events carry what a UI, a trace or a trajectory eval may see. Tool events carry the
tool, outcome, error *class name*, duration, idempotency key, side-effect class, the
approval decision and the application ``items``; they never carry the internal error
text of an unexpected tool exception (``ToolExecution.error_detail``), which can leak
internals: the loop logs that at WARNING on the ``kit.agents`` logger instead. Model
errors carry the error class and message of the :class:`~kit.llm.errors.LLMError`
(written by our adapters, no secrets).

Media jobs
----------
A media job (one image / video / speech / music generation, run through the idempotent
job table in ``studio.media.jobs``) emits :class:`MediaJobStarted` right before the
provider is called (so "no media spend before approval" is "no ``MediaJobStarted``
before the approval event"), then :class:`MediaJobFinished` (with the dollars charged)
or :class:`MediaJobFailed`. A job served from the table without calling the provider
emits only :class:`MediaJobCacheHit`. A job refused by the run's dollar budget emits
:class:`BudgetTripped` with ``where="before_media"`` and no ``MediaJobStarted``. Their
span is ``job/<key[:16]>`` under the caller's span. They are emitted by whichever
emitter the caller passes (one per stage step), numbered like any other event.

Scores
------
When a scorer has scored an artifact (a keyframe candidate) and written the scores to the
artifact's manifest (``ArtifactStore.annotate``), the caller emits :class:`ScoreRecorded`
with the values and the scoring models, so "a scorer ran before a frame was accepted" is
"a ``ScoreRecorded`` for that artifact precedes its acceptance", and the stage marks the
acceptance with :class:`ArtifactAccepted`.

Delivery
--------
An :class:`EventEmitter` delivers each event, in order, to every :class:`EventSink`
(sync ``write``, like the ledger's sinks: keep them fast; a sink that raises is logged and
skipped, an event never fails a run), to LangGraph's stream (``stream_mode="custom"``,
the :class:`Event` object itself) and, for a nested agent, up to its parent's emitter.

Delivery guarantees
-------------------
* **Numbering.** Numbered events of one invocation get ``seq`` 0, 1, 2, ... (the counter
  is checkpointed). Notifications (:class:`ModelDelta`, :class:`RunPaused`,
  :class:`RunFailed`) carry the next ``seq`` without consuming it; their
  :attr:`Event.key` adds their type (deltas also their index), so keys never collide.
* Within one process, every event is delivered exactly once, with these documented
  *identical re-deliveries* (same key, same content except ``at``):
  :class:`ApprovalRequested` and :class:`RunPaused` again each time a client re-runs a
  paused thread without answering. (A tool that pauses does not re-deliver
  :class:`ToolBatchStarted` / :class:`ToolCallStarted`: the step that started it is
  committed before the pause goes through.)
* :class:`ModelDelta` events are ephemeral UI events, not written to sinks unless the
  sink asks for them (``include_deltas``).
* A run that stops ends with :class:`RunFinished`; a run that pauses emits
  :class:`RunPaused`; an exception that propagates out of a step emits
  :class:`RunFailed` (cancellation emits nothing: the step simply never happened).
* After a process crash, the events of the step that was in flight are emitted again
  when the run resumes, with the same ``seq`` numbers (the step restarts from the last
  checkpoint and ``seq`` restarts from the checkpointed counter). Consumers that need a
  crash-proof log key events by :attr:`Event.key` and keep the last one.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import IO, Annotated, Any, ClassVar, Literal, Protocol, runtime_checkable

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter

from kit.llm.types import Usage
from kit.runtime.budgets import BudgetTrip, BudgetUsage

__all__ = [
    "AnyEvent",
    "ApprovalDecided",
    "ApprovalRequested",
    "ArtifactAccepted",
    "BudgetTripped",
    "ContextCleared",
    "ContextCompacted",
    "ErrorInfo",
    "Event",
    "EventEmitter",
    "EventSink",
    "JsonlEventSink",
    "LoopDetected",
    "MediaJobCacheHit",
    "MediaJobFailed",
    "MediaJobFinished",
    "MediaJobStarted",
    "MemoryEventSink",
    "ModelCallFinished",
    "ModelCallStarted",
    "ModelDelta",
    "ModelStreamRestarted",
    "RepairApplied",
    "RunFailed",
    "RunFinished",
    "RunPaused",
    "RunStarted",
    "ScoreRecorded",
    "StopInfo",
    "ToolBatchStarted",
    "ToolCallFinished",
    "ToolCallRef",
    "ToolCallStarted",
    "events_of_type",
    "parse_event",
    "read_events_jsonl",
]

log = logging.getLogger(__name__)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ErrorInfo(_Frozen):
    """A serialisable description of an error (class name + message + flags)."""

    type: str
    message: str
    retryable: bool | None = None
    status_code: int | None = None

    @classmethod
    def of(cls, exc: BaseException) -> ErrorInfo:
        return cls(
            type=type(exc).__name__,
            message=str(exc),
            retryable=getattr(exc, "retryable", None),
            status_code=getattr(exc, "status_code", None),
        )


class StopInfo(_Frozen):
    """Why an agent run stopped, with enough detail to act on.

    ``reason`` is an :class:`kit.agents.loop.StopReason` value (a string here, so the
    runtime package does not depend on the agents package).
    """

    reason: str
    detail: str = ""
    turn: int = 0
    model_stop_reason: str | None = None
    """The model's own stop reason for the last call (``max_tokens``, ``refusal``, ...)."""
    budget_trip: BudgetTrip | None = None
    loop: dict[str, Any] | None = None
    """For ``loop_detected``: kind, tools, repeats."""
    error: ErrorInfo | None = None


class ToolCallRef(_Frozen):
    id: str
    name: str
    invalid_arguments: bool = False


# --------------------------------------------------------------------------- events


class Event(_Frozen):
    """Envelope shared by every event (see the module docstring)."""

    type: Any
    """The event kind (a string literal per subclass; the discriminator)."""
    run_id: str
    invocation_id: str
    root_invocation_id: str
    parent_invocation_id: str | None = None
    agent: str
    stage: str | None = None
    seq: int
    span_id: str
    parent_span_id: str | None = None
    at: AwareDatetime

    numbered: ClassVar[bool] = True
    """Numbered events each consume a ``seq``. Notifications (:class:`ModelDelta`,
    :class:`RunPaused`, :class:`RunFailed`) carry the *next* ``seq`` without consuming
    it, and their key names their type."""

    @property
    def key(self) -> str:
        """Idempotency key: ``<invocation_id>:<seq>`` (notifications add their type)."""
        if self.numbered:
            return f"{self.invocation_id}:{self.seq}"
        return f"{self.invocation_id}:{self.seq}:{self.type}"


class RunStarted(Event):
    type: Literal["run_started"] = "run_started"
    provider: str
    model: str
    continued_thread: bool = False
    """The thread already had history (a later run on the same conversation)."""
    input_messages: int = 0
    budget: dict[str, Any] | None = None


class RunFinished(Event):
    type: Literal["run_finished"] = "run_finished"
    stop: StopInfo
    turns: int
    usage: Usage
    elapsed_s: float
    """Committed running time of the run (see ``kit.runtime.budgets``)."""
    budget: BudgetUsage | None = None
    """The agent scope's budget usage: turns, tokens and dollars (sub-agents' tokens and
    dollars included), seconds."""


class RunPaused(Event):
    """The run paused at an interrupt (an approval request, or a tool's own question such
    as an interview question). Notification: re-delivered identically if a client re-runs
    the paused thread without answering."""

    numbered: ClassVar[bool] = False
    type: Literal["run_paused"] = "run_paused"
    turn: int
    interrupts: list[Any]
    """The interrupt values (JSON), in the order LangGraph raised them."""
    interrupt_ids: list[str] = Field(default_factory=list)
    """LangGraph's interrupt ids (what ``Command(resume={id: value})`` answers)."""

    @property
    def key(self) -> str:
        """Includes the interrupt ids: one tool asking twice pauses twice at one ``seq``."""
        return f"{self.invocation_id}:{self.seq}:{self.type}:{'+'.join(self.interrupt_ids)}"


class RunFailed(Event):
    """An exception propagated out of the run (a bug class of ``LLMError``, a tool bug
    with ``on_internal_error="raise"``, a missing dependency, ...). Notification: the
    run's last checkpoint is intact; a resume re-runs the failed step."""

    numbered: ClassVar[bool] = False
    type: Literal["run_failed"] = "run_failed"
    error: ErrorInfo


class ModelCallStarted(Event):
    type: Literal["model_call_started"] = "model_call_started"
    turn: int
    provider: str
    model: str
    streamed: bool
    messages: int
    input_tokens_estimate: int | None = None
    """The request's input tokens as counted before the call (agents with a context
    policy, see ``kit.context``; None otherwise)."""


class ModelDelta(Event):
    """A streamed fragment (ephemeral; see "Delivery guarantees")."""

    numbered: ClassVar[bool] = False

    @property
    def key(self) -> str:
        return f"{self.invocation_id}:{self.seq}:delta:{self.delta_index}"

    type: Literal["model_delta"] = "model_delta"
    turn: int
    kind: Literal["text", "reasoning", "tool_call_args", "tool_call_start"]
    index: int
    text: str = ""
    tool_call_id: str | None = None
    tool_name: str | None = None
    delta_index: int


class ModelStreamRestarted(Event):
    """Everything streamed so far for this call is void (structured-output repair, or a
    router fallback mid-stream)."""

    type: Literal["model_stream_restarted"] = "model_stream_restarted"
    turn: int
    reason: str


class ModelCallFinished(Event):
    type: Literal["model_call_finished"] = "model_call_finished"
    turn: int
    provider: str
    model: str
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float | None = None
    stop_reason: str | None = None
    request_id: str | None = None
    tool_calls: list[ToolCallRef] = Field(default_factory=list)
    error: ErrorInfo | None = None


class ToolBatchStarted(Event):
    type: Literal["tool_batch_started"] = "tool_batch_started"
    turn: int
    calls: list[ToolCallRef]


class ToolCallStarted(Event):
    """A call is about to run (after validation, approval and a concurrency slot): once
    per call that actually starts, never for resumed, deduplicated, denied, skipped or
    pre-failed calls (from the executor's start hook)."""

    type: Literal["tool_call_started"] = "tool_call_started"
    turn: int
    call_id: str
    tool: str
    index: int
    idempotency_key: str
    side_effect: str


class ToolCallFinished(Event):
    type: Literal["tool_call_finished"] = "tool_call_finished"
    turn: int
    call_id: str
    tool: str
    outcome: str
    """A :class:`kit.tools.ToolOutcome` value, or ``lost`` (the process died while the
    call was running: it may or may not have executed) or ``not_executed`` (the run
    stopped before the call ran)."""
    is_error: bool
    duration_ms: float = 0.0
    idempotency_key: str | None = None
    side_effect: str | None = None
    error_type: str | None = None
    approved: bool | None = None
    """For calls that needed approval: the decision."""
    deduplicated_of: str | None = None
    items: list[Any] = Field(default_factory=list)
    """Application items (JSON form). Never sent to the model."""


class ApprovalRequested(Event):
    type: Literal["approval_requested"] = "approval_requested"
    turn: int
    requests: list[dict[str, Any]]
    """``ApprovalRequest`` dicts: call id, tool, canonical arguments, idempotency key."""


class ApprovalDecided(Event):
    type: Literal["approval_decided"] = "approval_decided"
    turn: int
    decisions: list[dict[str, Any]]
    """``{"call_id", "approved", "reason", "bound"}`` per answered call."""


class BudgetTripped(Event):
    type: Literal["budget_tripped"] = "budget_tripped"
    trip: BudgetTrip
    where: Literal["before_model", "before_tools", "deadline", "before_media"]


class ContextCleared(Event):
    """The loop replaced old tool results with stubs (``kit.context``)."""

    type: Literal["context_cleared"] = "context_cleared"
    turn: int
    """The turn about to be called."""
    message_ids: list[str]
    """The tool messages cleared."""
    tokens_before: int
    tokens_after: int
    """Estimated input tokens of the request before and after."""
    trigger: int
    """The estimate above which the context is edited."""
    goal: int
    """The estimate an edit aims below (compaction follows a clearing that does not
    get there)."""


class ContextCompacted(Event):
    """The loop replaced older messages with a summary written by one model call (its
    usage is in the ledger under ``call_purpose=context_compaction``)."""

    type: Literal["context_compacted"] = "context_compacted"
    turn: int
    message_ids: list[str]
    """The messages the summary replaced (in this compaction)."""
    tokens_before: int
    tokens_after: int
    trigger: int
    goal: int
    summary_chars: int
    usage: Usage = Field(default_factory=Usage)
    """Usage of the summary call."""


class LoopDetected(Event):
    type: Literal["loop_detected"] = "loop_detected"
    turn: int
    kind: Literal["repeat", "cycle"]
    tools: list[str]
    repeats: int
    period: int = 1
    action: Literal["nudge", "stop"]


class RepairApplied(Event):
    """The loop answered or repaired tool calls itself (they were not executed, or their
    result was lost)."""

    type: Literal["repair_applied"] = "repair_applied"
    reason: str
    actions: list[dict[str, Any]]


class _MediaJobEvent(Event):
    job_key: str
    """The job key (sha256 of the canonical media request)."""
    kind: str
    """``image``, ``video``, ``tts`` or ``music``."""
    provider: str
    model: str


class MediaJobStarted(_MediaJobEvent):
    """The provider is about to be called (money may be spent from here on)."""

    type: Literal["media_job_started"] = "media_job_started"
    attempt: int
    """1 for the first provider call of this key, then 2, 3, ... across processes."""
    reason: Literal["new", "retry_failed", "reclaimed", "artifact_missing"]
    """``new`` (no job yet), ``retry_failed`` (the last attempt failed), ``reclaimed`` (a
    process died while running it), ``artifact_missing`` (succeeded, but the stored output
    is gone)."""


class MediaJobFinished(_MediaJobEvent):
    type: Literal["media_job_finished"] = "media_job_finished"
    attempt: int
    artifact: str
    """sha256 of the output in the artifact store."""
    media_type: str
    cost: Decimal
    """Dollars charged by this provider call (also in the ledger)."""
    latency_ms: float


class MediaJobCacheHit(_MediaJobEvent):
    """Served from the job table: the provider was not called and nothing was charged."""

    type: Literal["media_job_cache_hit"] = "media_job_cache_hit"
    artifact: str
    media_type: str
    original_cost: Decimal
    """What the job cost when it ran (not charged again)."""


class MediaJobFailed(_MediaJobEvent):
    type: Literal["media_job_failed"] = "media_job_failed"
    attempt: int
    error: ErrorInfo
    latency_ms: float


class ScoreRecorded(Event):
    """An artifact's scores were computed and written to its manifest."""

    type: Literal["score_recorded"] = "score_recorded"
    artifact: str
    """sha256 of the scored artifact."""
    namespace: str
    """The manifest annotation namespace the scores were written to (e.g. ``scores``)."""
    scores: dict[str, float]
    """Metric name -> value (e.g. ``alignment``, ``aesthetic``, ``consistency:<name>``)."""
    models: dict[str, str]
    """Metric name -> the scoring model (id@revision) that produced it."""


class ArtifactAccepted(Event):
    """A stage accepted an artifact as its output for one subject (a keyframe for a shot)."""

    type: Literal["artifact_accepted"] = "artifact_accepted"
    artifact: str
    """sha256 of the accepted artifact."""
    subject: str
    """What it was accepted for (e.g. the shot id ``sc01-sh02``)."""
    passed: bool
    """It passed the stage's gate (False: the best candidate that failed it)."""
    attempt: int
    """The attempt (prompt revision) it came from, 1-based."""


AnyEvent = Annotated[
    RunStarted
    | RunFinished
    | ModelCallStarted
    | ModelDelta
    | ModelStreamRestarted
    | ModelCallFinished
    | ToolBatchStarted
    | ToolCallStarted
    | ToolCallFinished
    | ApprovalRequested
    | ApprovalDecided
    | BudgetTripped
    | ContextCleared
    | ContextCompacted
    | LoopDetected
    | RepairApplied
    | RunPaused
    | RunFailed
    | MediaJobStarted
    | MediaJobFinished
    | MediaJobCacheHit
    | MediaJobFailed
    | ScoreRecorded
    | ArtifactAccepted,
    Field(discriminator="type"),
]
_ADAPTER: TypeAdapter[Any] = TypeAdapter(AnyEvent)


# --------------------------------------------------------------------------- sinks


@runtime_checkable
class EventSink(Protocol):
    """Receives events in order. ``write`` must be fast and must not block on I/O for long
    (it runs on the event loop)."""

    def write(self, event: Event) -> None: ...


class MemoryEventSink:
    """Keeps events in a list (tests, evals)."""

    def __init__(self, *, include_deltas: bool = True) -> None:
        self.include_deltas = include_deltas
        self.events: list[Event] = []

    def write(self, event: Event) -> None:
        if isinstance(event, ModelDelta) and not self.include_deltas:
            return
        self.events.append(event)

    def of_type[E: Event](self, cls: type[E]) -> list[E]:
        return [e for e in self.events if isinstance(e, cls)]

    def types(self) -> list[str]:
        return [e.type for e in self.events]

    def clear(self) -> None:
        self.events.clear()


class JsonlEventSink:
    """Appends one JSON line per event (deltas skipped unless ``include_deltas``)."""

    def __init__(self, path: str | Path, *, include_deltas: bool = False) -> None:
        self.path = Path(path)
        self.include_deltas = include_deltas
        self._lock = threading.Lock()
        self._fh: IO[str] | None = None

    def write(self, event: Event) -> None:
        if isinstance(event, ModelDelta) and not self.include_deltas:
            return
        line = event.model_dump_json() + "\n"
        with self._lock:
            if self._fh is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._fh = self.path.open("a", encoding="utf-8")
            self._fh.write(line)
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None


def read_events_jsonl(path: str | Path) -> list[Event]:
    """Load events written by :class:`JsonlEventSink` (typed by their ``type``)."""
    out: list[Event] = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                out.append(_ADAPTER.validate_json(line))
    return out


def parse_event(data: dict[str, Any]) -> Event:
    """A typed event from its JSON form."""
    return _ADAPTER.validate_python(data)


# --------------------------------------------------------------------------- emitter

Forward = Callable[[Event], None]


class EventEmitter:
    """Builds envelopes, numbers events and delivers them (see the module docstring).

    One emitter is created per graph step; ``seq`` starts from the checkpointed counter
    and :attr:`next_seq` is written back with the step's state update.
    """

    def __init__(
        self,
        *,
        envelope: dict[str, Any],
        seq: int,
        sinks: Sequence[EventSink] = (),
        writer: Callable[[Any], None] | None = None,
        forward: Forward | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._envelope = envelope
        self.next_seq = seq
        self.sinks = tuple(sinks)
        self.writer = writer
        self.forward = forward
        self._now = now or (lambda: datetime.now(UTC))

    def emit[E: Event](
        self, cls: type[E], *, span_id: str, parent_span_id: str | None, **fields: Any
    ) -> E:
        event = cls(
            **self._envelope,
            seq=self.next_seq,
            span_id=span_id,
            parent_span_id=parent_span_id,
            at=self._now(),
            **fields,
        )
        self.next_seq += 1
        self.deliver(event)
        return event

    def notify[E: Event](
        self, cls: type[E], *, span_id: str, parent_span_id: str | None, **fields: Any
    ) -> E:
        """A notification (``numbered = False``): carries the next ``seq``, consumes none."""
        assert not cls.numbered
        event = cls(
            **self._envelope,
            seq=self.next_seq,
            span_id=span_id,
            parent_span_id=parent_span_id,
            at=self._now(),
            **fields,
        )
        self.deliver(event)
        return event

    def delta(self, *, seq: int, span_id: str, parent_span_id: str | None, **fields: Any) -> None:
        """An ephemeral :class:`ModelDelta` (does not consume a ``seq``)."""
        self.deliver(
            ModelDelta(
                **self._envelope,
                seq=seq,
                span_id=span_id,
                parent_span_id=parent_span_id,
                at=self._now(),
                **fields,
            )
        )

    def deliver(self, event: Event) -> None:
        """Deliver to sinks, the LangGraph stream and the parent (never raises)."""
        for sink in self.sinks:
            try:
                sink.write(event)
            except Exception:
                log.exception("event sink %r failed on %s", sink, event.type)
        if self.writer is not None:
            try:
                self.writer(event)
            except Exception:
                log.exception("LangGraph stream writer failed on %s", event.type)
        if self.forward is not None:
            try:
                self.forward(event)
            except Exception:
                log.exception("forwarding %s to the parent agent failed", event.type)


def events_of_type[E: Event](events: Iterable[Event], cls: type[E]) -> list[E]:
    return [e for e in events if isinstance(e, cls)]
