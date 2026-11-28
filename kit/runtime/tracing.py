"""OpenTelemetry traces built from the typed event stream (GenAI semantic conventions).

:class:`TracingSink` is an :class:`~kit.runtime.events.EventSink`: give it to an agent
(``Agent(sinks=[...])`` or ``RunContext(sinks=[...])``) and every agent run becomes spans
in one trace per pipeline run. Nothing in the loop knows about OpenTelemetry.

Span tree
---------
One trace per ``run_id``; inside it the event envelope's span tree::

    invoke_agent <agent>                   one per agent invocation (root, or nested)
      chat <model>                         one per model call
      tool_batch                           one per turn with tool calls
        execute_tool <tool>                one per tool call
        invoke_agent <child>               an agent run inside one of the batch's tools

Several root agents with the same ``run_id`` (the stages of a pipeline run) are several
root spans of the same trace (no event marks a pipeline run's start and end, so no
synthetic run span is made). Start and end times are the events' timestamps. Approvals,
pauses, budget trips, loop detection, stream restarts and repairs are span events.

Ids, pauses and re-delivery
---------------------------
* **Deterministic ids.** The trace id is a hash of ``run_id``; the span id of every span
  other spans can point at (agent runs and tool batches) is a hash of its envelope span
  id. A later process, or a nested agent, can therefore name its parent span without
  having seen it. Model-call and tool-call spans (leaves) get random ids. Ids are planned
  through :class:`EventIdGenerator`, so the tracer provider must use it
  (:func:`tracer_provider` does).
* **Pause and resume.** OpenTelemetry exports only ended spans, and a paused run may be
  resumed days later in another process, so :class:`~kit.runtime.events.RunPaused` ends
  every open span of the invocation (marked ``kit.paused``). When events of that
  invocation arrive again (in this process or another), a **resumed segment** opens: a
  span ``invoke_agent <agent>`` marked ``kit.resumed``, child of the paused run span, with
  its own deterministic id (hash of the run span id and the key of the first event after
  the resume). Model calls and batches after the resume hang under the segment; tool calls
  of a batch that was open at the pause hang under that (ended) batch span; the
  segment ends with the run (stop reason, usage). A pause → resume → pause → resume run is
  one paused run span with two segments under it. :class:`~kit.runtime.events.RunFailed`
  is handled the same way (a resume re-runs the failed step).
* **No duplicates, within one process.** A sink ignores events whose
  :attr:`~kit.runtime.events.Event.key` it has already seen (the loop re-delivers
  ``ApprovalRequested`` / ``RunPaused`` when a paused thread is re-run without an answer),
  and events of an invocation whose ``RunFinished`` it has seen. A ``RunFailed`` at
  ``seq`` *n* forgets the invocation's keys from *n* on: a resume re-runs the failed step
  with the same numbers, and its spans are recorded. Deduplication is per sink: a new
  process that re-runs a paused thread without an answer records a short resumed segment
  that pauses again. A tool call that paused itself and finishes after the resume is a
  second ``execute_tool`` span (same call id) marked ``kit.resumed``.
* **Flushing.** The sink flushes the provider after ``RunPaused``, ``RunFailed`` and a
  root agent's ``RunFinished`` (the moments a process may be parked or killed), so a batch
  processor's delay cannot lose the spans of a paused run. After a process *crash* while
  running, the spans that were open in the dead process are lost (an OpenTelemetry
  property); the rest of the trace still joins by id.

Content
-------
Off by default: no message text, tool arguments, tool items, interrupt payloads or
approval reasons are recorded. ``capture_content=True`` adds what the events carry:
the streamed completion (``gen_ai.output.messages``, streaming agents only), tool-call
arguments (from the stream or from approval requests), tool items, interrupt payloads and
approval reasons. Prompts (input messages) and tool results are not in the events.

Cost
----
With ``ledger=``, each model-call span gets the dollar cost of the ledger entries recorded
for its invocation while the call ran (retries and repair calls included), and the prompt
identity from their labels (``RenderedPrompt.labels()``). Tokens come from the event (the
accepted response's usage, as the convention asks).

Export
------
:func:`tracer_provider` exports over OTLP/HTTP when the standard
``OTEL_EXPORTER_OTLP_ENDPOINT`` (or ``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT``) is set, with
headers from ``OTEL_EXPORTER_OTLP_HEADERS`` (or ``..._TRACES_HEADERS``); otherwise it
writes spans as JSON lines to a local file. :func:`render_trace` prints a recorded trace
as an indented tree, from memory or from that file. Call ``provider.shutdown()`` before
the process exits (it flushes the OTLP batch).

**Langfuse — NOT VERIFIED** (no Langfuse keys on the machine this was built on). Per
Langfuse's OpenTelemetry documentation (read November 2026,
https://langfuse.com/integrations/native/opentelemetry): OTLP over HTTP (protobuf or
JSON; no gRPC), Basic auth with ``base64("<public key>:<secret key>")``, and the header
``x-langfuse-ingestion-version=4`` for real-time ingestion::

    OTEL_EXPORTER_OTLP_ENDPOINT=https://cloud.langfuse.com/api/public/otel
    #   US: https://us.cloud.langfuse.com/api/public/otel
    #   self-hosted (Langfuse >= 3.22): http://localhost:3000/api/public/otel
    OTEL_EXPORTER_OTLP_HEADERS="Authorization=Basic ${AUTH},x-langfuse-ingestion-version=4"
    #   AUTH=$(printf '%s' "pk-lf-...:sk-lf-..." | base64 -w 0)

The exporter appends ``/v1/traces`` to ``OTEL_EXPORTER_OTLP_ENDPOINT``. Langfuse reads
``gen_ai.*`` attributes (model, usage) and the ``langfuse.*`` ones in the naming table
below (observation type, cost, prompt link).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.sdk.trace.id_generator import RandomIdGenerator
from opentelemetry.trace import NonRecordingSpan, Span, SpanContext, SpanKind, Status, StatusCode

from kit.llm.ledger import Ledger, LedgerEntry
from kit.llm.types import Usage
from kit.runtime.budgets import INVOCATION_LABEL
from kit.runtime.events import (
    ApprovalDecided,
    ApprovalRequested,
    BudgetTripped,
    Event,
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
    ToolBatchStarted,
    ToolCallFinished,
    ToolCallStarted,
)

__all__ = [
    "DEFAULT_TRACE_FILE",
    "SEMCONV",
    "SEMCONV_URL",
    "EventIdGenerator",
    "JsonlSpanExporter",
    "SpanRecord",
    "TracingSink",
    "read_spans_jsonl",
    "render_trace",
    "span_exporter_from_env",
    "span_id_for",
    "trace_id_for",
    "tracer_provider",
]

# =========================================================================== naming layer
# Everything that depends on how the conventions (or Langfuse) spell things is here.

SEMCONV = "OpenTelemetry GenAI semantic conventions v0.1.0 (2026-11-21)"
SEMCONV_URL = "https://github.com/open-telemetry/semantic-conventions-genai/tree/v0.1.0/docs/gen-ai"

OP_AGENT = "invoke_agent"  # gen_ai.invoke_agent.internal span: "invoke_agent {agent}", INTERNAL
OP_CHAT = "chat"  # gen_ai.client.inference span: "chat {request model}", CLIENT
OP_TOOL = "execute_tool"  # gen_ai.execute_tool span: "execute_tool {tool}", INTERNAL
TOOL_BATCH = "tool_batch"  # ours: the conventions have no span for a batch of tool calls


class GenAI:
    """Convention attribute keys (semantic-conventions-genai v0.1.0)."""

    OPERATION = "gen_ai.operation.name"
    PROVIDER = "gen_ai.provider.name"
    AGENT_NAME = "gen_ai.agent.name"
    REQUEST_MODEL = "gen_ai.request.model"
    REQUEST_STREAM = "gen_ai.request.stream"
    RESPONSE_MODEL = "gen_ai.response.model"
    FINISH_REASONS = "gen_ai.response.finish_reasons"
    INPUT_TOKENS = "gen_ai.usage.input_tokens"  # includes cached input
    OUTPUT_TOKENS = "gen_ai.usage.output_tokens"  # includes reasoning
    CACHE_READ_TOKENS = "gen_ai.usage.cache_read.input_tokens"
    CACHE_WRITE_TOKENS = "gen_ai.usage.cache_write.input_tokens"
    REASONING_TOKENS = "gen_ai.usage.reasoning.output_tokens"
    TOOL_NAME = "gen_ai.tool.name"
    TOOL_CALL_ID = "gen_ai.tool.call.id"
    TOOL_TYPE = "gen_ai.tool.type"
    PROMPT_NAME = "gen_ai.prompt.name"
    PROMPT_VERSION = "gen_ai.prompt.version"
    ERROR_TYPE = "error.type"
    # opt-in content
    OUTPUT_MESSAGES = "gen_ai.output.messages"
    TOOL_CALL_ARGUMENTS = "gen_ai.tool.call.arguments"


class Kit:
    """Our own attributes, for what the conventions do not cover."""

    RUN_ID = "kit.run_id"
    STAGE = "kit.stage"
    INVOCATION_ID = "kit.invocation_id"
    TURN = "kit.turn"
    REQUEST_ID = "kit.request_id"
    COST_USD = "kit.cost.usd"
    UNPRICED_CALLS = "kit.cost.unpriced_calls"
    BILLED_CALLS = "kit.ledger.calls"
    STOP_REASON = "kit.stop.reason"
    STOP_DETAIL = "kit.stop.detail"
    TURNS = "kit.turns"
    BUDGET_DOLLARS = "kit.budget.dollars"
    BUDGET_TOKENS = "kit.budget.tokens"
    PAUSED = "kit.paused"
    RESUMED = "kit.resumed"
    TOOL_OUTCOME = "kit.tool.outcome"
    TOOL_SIDE_EFFECT = "kit.tool.side_effect"
    TOOL_APPROVED = "kit.tool.approved"
    TOOL_DEDUPLICATED_OF = "kit.tool.deduplicated_of"
    TOOL_CALLS = "kit.tool.calls"
    # opt-in content
    TOOL_ITEMS = "kit.tool.items"
    INTERRUPTS = "kit.interrupts"
    REASONS = "kit.approval.reasons"
    ARGUMENTS = "kit.approval.arguments"


class Langfuse:
    """Langfuse's own attributes (https://langfuse.com/integrations/native/opentelemetry)."""

    TYPE = "langfuse.observation.type"  # agent | generation | tool | span | ...
    COST_DETAILS = "langfuse.observation.cost_details"  # JSON string {"total": dollars}
    PROMPT_NAME = "langfuse.observation.prompt.name"  # links a Langfuse-managed prompt
    PROMPT_VERSION = "langfuse.observation.prompt.version"  # its integer version


#: Our provider ids → ``gen_ai.provider.name`` well-known values (others pass through).
PROVIDER_NAMES = {"anthropic": "anthropic", "gemini": "gcp.gemini", "openai": "openai"}

#: Span events (``kit.<event type>``).
EVENT_PREFIX = "kit."


def usage_attributes(usage: Usage) -> dict[str, int]:
    """Token usage by type; breakdowns only when non-zero (as the conventions ask)."""
    out = {GenAI.INPUT_TOKENS: usage.total_input_tokens, GenAI.OUTPUT_TOKENS: usage.output_tokens}
    for key, value in (
        (GenAI.CACHE_READ_TOKENS, usage.cache_read_tokens),
        (GenAI.CACHE_WRITE_TOKENS, usage.cache_write_tokens + usage.cache_write_long_tokens),
        (GenAI.REASONING_TOKENS, usage.reasoning_tokens),
    ):
        if value:
            out[key] = value
    return out


def prompt_attributes(labels: Mapping[str, str]) -> dict[str, Any]:
    """Prompt identity from run labels (``RenderedPrompt.labels()``)."""
    if not labels.get("prompt"):
        return {}
    out: dict[str, Any] = {GenAI.PROMPT_NAME: labels["prompt"]}
    if labels.get("prompt_version"):
        out[GenAI.PROMPT_VERSION] = labels["prompt_version"]
    revision = labels.get("prompt_revision", "")
    if labels.get("prompt_source") == "langfuse" and revision.isdigit():
        out[Langfuse.PROMPT_NAME] = labels["prompt"]
        out[Langfuse.PROMPT_VERSION] = int(revision)
    return out


# =========================================================================== ids


def _hash(prefix: str, value: str, nbytes: int) -> int:
    n = int.from_bytes(hashlib.sha256(f"{prefix}:{value}".encode()).digest()[:nbytes], "big")
    return n or 1  # 0 is the invalid id


def trace_id_for(run_id: str) -> int:
    """The trace id of a run (every span of every agent with this ``run_id``)."""
    return _hash("trace", run_id, 16)


def span_id_for(envelope_span_id: str) -> int:
    """The span id of an agent run or tool batch, from its envelope span id."""
    return _hash("span", envelope_span_id, 8)


_PLANNED: ContextVar[tuple[int, int | None] | None] = ContextVar("kit_planned_ids", default=None)


class EventIdGenerator(RandomIdGenerator):
    """Random ids, except the ones :class:`TracingSink` plans while it starts a span."""

    def generate_trace_id(self) -> int:
        planned = _PLANNED.get()
        return planned[0] if planned is not None else super().generate_trace_id()

    def generate_span_id(self) -> int:
        planned = _PLANNED.get()
        if planned is not None and planned[1] is not None:
            return planned[1]
        return super().generate_span_id()


# =========================================================================== the sink


FLUSH_TIMEOUT_MS = 5000
"""How long a flush (after a pause, a failure, a root run's end) may block."""

#: Tool outcomes of calls that ran. ``ToolCallStarted`` is emitted for every call that
#: starts, except one resumed after a pause: such a call finishing without a span is resumed.
_RAN = frozenset({"ok", "tool_error", "timeout", "internal_error"})


def _ns(at: datetime) -> int:
    return int(at.timestamp() * 1_000_000) * 1000


def _is_run(event: Event, span_id: str) -> bool:
    return span_id == event.invocation_id


@dataclass
class _Open:
    span: Span
    key: str
    invocation_id: str
    kind: str  # run | model | batch | tool
    ledger_mark: int = 0
    parts: dict[int, dict[str, Any]] = field(default_factory=dict)  # streamed output


class TracingSink:
    """Builds OpenTelemetry spans from agent events (see the module docstring)."""

    def __init__(
        self,
        provider: TracerProvider,
        *,
        ledger: Ledger | None = None,
        capture_content: bool = False,
    ) -> None:
        if not isinstance(provider.id_generator, EventIdGenerator):
            raise ValueError(
                "TracingSink needs a TracerProvider(id_generator=EventIdGenerator()) "
                "(tracer_provider() builds one): span ids are derived from the events"
            )
        self._provider = provider
        self._tracer = provider.get_tracer(__name__)
        self.ledger = ledger
        self.capture_content = capture_content
        self._open: dict[str, _Open] = {}
        self._seen: dict[str, dict[str, int]] = {}  # open invocations: event key → seq
        self._used: set[int] = set()  # derived span ids already given out by this sink
        self._finished: set[str] = set()  # invocations that ended (their keys are dropped)
        self._args: dict[str, dict[str, Any]] = {}  # content: invocation → call id → args

    # ------------------------------------------------------------------ dispatch

    def write(self, event: Event) -> None:
        if isinstance(event, ModelDelta):
            if self.capture_content:
                self._delta(event)
            return
        if event.invocation_id in self._finished:
            return
        seen = self._seen.setdefault(event.invocation_id, {})
        if event.key in seen:
            return
        seen[event.key] = event.seq
        if isinstance(event, RunStarted):
            self._run_started(event)
        elif isinstance(event, RunFinished):
            self._run_finished(event)
        elif isinstance(event, RunPaused | RunFailed):
            self._run_stopped(event)
        elif isinstance(event, ModelCallStarted):
            self._model_started(event)
        elif isinstance(event, ModelCallFinished):
            self._model_finished(event)
        elif isinstance(event, ToolBatchStarted):
            self._batch_started(event)
        elif isinstance(event, ToolCallStarted):
            self._tool_started(event)
        elif isinstance(event, ToolCallFinished):
            self._tool_finished(event)
        else:
            self._point(event)

    # ------------------------------------------------------------------ runs

    def _run_started(self, e: RunStarted) -> None:
        self._start(
            e,
            "run",
            f"{OP_AGENT} {e.agent}",
            {
                GenAI.OPERATION: OP_AGENT,
                GenAI.AGENT_NAME: e.agent,
                GenAI.REQUEST_MODEL: e.model,
                Langfuse.TYPE: "agent",
            },
            planned=span_id_for(e.span_id),
        )

    def _run(self, e: Event) -> _Open:
        """The invocation's open run span, or a new resumed segment of it."""
        inv = e.invocation_id
        if inv in self._open:
            return self._open[inv]
        parent = self._reference(e, inv)
        return self._start(
            e,
            "run",
            f"{OP_AGENT} {e.agent}",
            {
                GenAI.OPERATION: OP_AGENT,
                GenAI.AGENT_NAME: e.agent,
                Kit.RESUMED: True,
                Langfuse.TYPE: "agent",
            },
            planned=span_id_for(f"{inv}#{e.key}"),
            parent=parent,
            key=inv,
        )

    def _run_finished(self, e: RunFinished) -> None:
        run = self._run(e)
        self._close_children(e.invocation_id, e.at)
        span = run.span
        span.set_attributes(usage_attributes(e.usage))
        span.set_attributes(
            {Kit.STOP_REASON: e.stop.reason, Kit.STOP_DETAIL: e.stop.detail, Kit.TURNS: e.turns}
        )
        if e.budget is not None:
            span.set_attributes(
                {Kit.BUDGET_DOLLARS: float(e.budget.dollars), Kit.BUDGET_TOKENS: e.budget.tokens}
            )
        if e.stop.reason != "completed":
            error_type = e.stop.error.type if e.stop.error is not None else e.stop.reason
            span.set_attribute(GenAI.ERROR_TYPE, error_type)
            span.set_status(Status(StatusCode.ERROR, f"{e.stop.reason}: {e.stop.detail}"))
        self._end(run, e.at)
        self._seen.pop(e.invocation_id, None)
        self._finished.add(e.invocation_id)
        self._args.pop(e.invocation_id, None)
        if e.parent_invocation_id is None:
            self._flush()

    def _run_stopped(self, e: RunPaused | RunFailed) -> None:
        """A pause or a failure ends every open span of the invocation (see "Ids, pauses
        and re-delivery"); a resume continues in a new segment."""
        run = self._run(e)
        if isinstance(e, RunPaused):
            attrs: dict[str, Any] = {Kit.TURN: e.turn, "kit.interrupt_ids": e.interrupt_ids}
            if self.capture_content:
                attrs[Kit.INTERRUPTS] = json.dumps(e.interrupts, default=str)
            run.span.add_event(EVENT_PREFIX + e.type, attrs, _ns(e.at))
            for o in self._of(e.invocation_id):
                o.span.set_attribute(Kit.PAUSED, True)
        else:
            run.span.set_attribute(GenAI.ERROR_TYPE, e.error.type)
            run.span.set_status(Status(StatusCode.ERROR, f"{e.error.type}: {e.error.message}"))
            run.span.add_event(EVENT_PREFIX + e.type, {"error.type": e.error.type}, _ns(e.at))
            # A resume re-runs the failed step with the same seq numbers: accept them again.
            seen = self._seen[e.invocation_id]
            for key in [k for k, seq in seen.items() if seq >= e.seq]:
                del seen[key]
        self._close_children(e.invocation_id, e.at)
        self._end(run, e.at)
        self._flush()

    def _flush(self) -> None:
        """Export what has ended now (a batch processor would otherwise wait)."""
        self._provider.force_flush(FLUSH_TIMEOUT_MS)

    # ------------------------------------------------------------------ model calls

    def _model_started(self, e: ModelCallStarted) -> None:
        self._close_children(e.invocation_id, e.at)  # the previous turn's batch
        o = self._start(
            e,
            "model",
            f"{OP_CHAT} {e.model}",
            {
                GenAI.OPERATION: OP_CHAT,
                GenAI.PROVIDER: PROVIDER_NAMES.get(e.provider, e.provider),
                GenAI.REQUEST_MODEL: e.model,
                GenAI.REQUEST_STREAM: e.streamed,
                Kit.TURN: e.turn,
                Langfuse.TYPE: "generation",
            },
            span_kind=SpanKind.CLIENT,
        )
        o.ledger_mark = len(self.ledger) if self.ledger is not None else 0

    def _model_finished(self, e: ModelCallFinished) -> None:
        o = self._open.get(e.span_id)
        if o is None:  # its start was before a failure / restart of the step
            started = e.at.timestamp() - (e.latency_ms or 0) / 1000
            o = self._start(
                e,
                "model",
                f"{OP_CHAT} {e.model}",
                {
                    GenAI.OPERATION: OP_CHAT,
                    GenAI.PROVIDER: PROVIDER_NAMES.get(e.provider, e.provider),
                    GenAI.REQUEST_MODEL: e.model,
                    Kit.TURN: e.turn,
                    Langfuse.TYPE: "generation",
                },
                span_kind=SpanKind.CLIENT,
                start_ns=int(started * 1_000_000) * 1000,
            )
            o.ledger_mark = len(self.ledger) if self.ledger is not None else 0
        span = o.span
        span.set_attribute(GenAI.RESPONSE_MODEL, e.model)
        span.set_attributes(usage_attributes(e.usage))
        if e.stop_reason is not None:
            span.set_attribute(GenAI.FINISH_REASONS, [e.stop_reason])
        if e.request_id is not None:
            span.set_attribute(Kit.REQUEST_ID, e.request_id)
        if e.error is not None:
            span.set_attribute(GenAI.ERROR_TYPE, e.error.type)
            span.set_status(Status(StatusCode.ERROR, f"{e.error.type}: {e.error.message}"))
        if self.ledger is not None:
            self._cost(o, e.invocation_id)
        if self.capture_content and o.parts:
            span.set_attribute(GenAI.OUTPUT_MESSAGES, self._output(o, e.invocation_id))
        self._end(o, e.at)

    def _cost(self, o: _Open, inv: str) -> None:
        assert self.ledger is not None
        entries: Sequence[LedgerEntry] = [
            x for x in self.ledger.entries[o.ledger_mark :] if x.labels.get(INVOCATION_LABEL) == inv
        ]
        if not entries:
            return
        priced = [x.cost_total for x in entries if x.cost_total is not None]
        cost = sum(priced, Decimal(0))
        o.span.set_attributes(
            {
                Kit.COST_USD: float(cost),
                Kit.BILLED_CALLS: len(entries),
                Langfuse.COST_DETAILS: json.dumps({"total": float(cost)}),
            }
        )
        if len(priced) < len(entries):
            o.span.set_attribute(Kit.UNPRICED_CALLS, len(entries) - len(priced))
        prompt = prompt_attributes(entries[-1].labels)
        if prompt:
            o.span.set_attributes(prompt)
            self._run_span_of(inv).set_attributes(prompt)

    def _delta(self, e: ModelDelta) -> None:
        o = self._open.get(e.span_id)
        if o is None:
            return
        if e.kind == "tool_call_start":
            o.parts[e.index] = {
                "type": "tool_call",
                "id": e.tool_call_id,
                "name": e.tool_name,
                "arguments": "",
            }
        elif e.kind == "tool_call_args":
            o.parts.setdefault(e.index, {"type": "tool_call", "arguments": ""})
            o.parts[e.index]["arguments"] += e.text
        else:
            part = o.parts.setdefault(e.index, {"type": e.kind, "content": ""})
            part["content"] += e.text

    def _output(self, o: _Open, inv: str) -> list[dict[str, Any]]:
        parts: list[dict[str, Any]] = []
        for _, part in sorted(o.parts.items()):
            if part["type"] == "tool_call":
                try:
                    args = json.loads(part["arguments"] or "{}")
                except ValueError:
                    args = part["arguments"]
                part = {**part, "arguments": args}
                if part.get("id"):
                    self._args.setdefault(inv, {})[part["id"]] = args
            parts.append(part)
        return [{"role": "assistant", "parts": parts}]

    # ------------------------------------------------------------------ tools

    def _batch_started(self, e: ToolBatchStarted) -> None:
        self._start(
            e,
            "batch",
            TOOL_BATCH,
            {Kit.TURN: e.turn, Kit.TOOL_CALLS: [c.name for c in e.calls]},
            planned=span_id_for(e.span_id),
        )

    def _tool_attributes(self, e: ToolCallStarted | ToolCallFinished) -> dict[str, Any]:
        attrs: dict[str, Any] = {
            GenAI.OPERATION: OP_TOOL,
            GenAI.TOOL_NAME: e.tool,
            GenAI.TOOL_CALL_ID: e.call_id,
            GenAI.TOOL_TYPE: "function",
            GenAI.AGENT_NAME: e.agent,
            Kit.TURN: e.turn,
            Langfuse.TYPE: "tool",
        }
        if e.side_effect is not None:
            attrs[Kit.TOOL_SIDE_EFFECT] = e.side_effect
        args = self._args.get(e.invocation_id, {}).get(e.call_id)
        if self.capture_content and args is not None:
            attrs[GenAI.TOOL_CALL_ARGUMENTS] = args
        return attrs

    def _tool_started(self, e: ToolCallStarted) -> None:
        self._start(e, "tool", f"{OP_TOOL} {e.tool}", self._tool_attributes(e))

    def _tool_finished(self, e: ToolCallFinished) -> None:
        o = self._open.get(e.span_id)
        if o is None:  # never started (denied, not executed, ...) or started before a pause
            start = _ns(e.at) - int(e.duration_ms * 1_000_000)
            attrs = self._tool_attributes(e)
            if e.outcome in _RAN and e.deduplicated_of is None:
                attrs[Kit.RESUMED] = True  # it ran, but its start was before a pause
            o = self._start(e, "tool", f"{OP_TOOL} {e.tool}", attrs, start_ns=start)
        span = o.span
        span.set_attribute(Kit.TOOL_OUTCOME, e.outcome)
        if e.approved is not None:
            span.set_attribute(Kit.TOOL_APPROVED, e.approved)
        if e.deduplicated_of is not None:
            span.set_attribute(Kit.TOOL_DEDUPLICATED_OF, e.deduplicated_of)
        if e.is_error:
            error_type = e.error_type or e.outcome
            span.set_attribute(GenAI.ERROR_TYPE, error_type)
            span.set_status(Status(StatusCode.ERROR, error_type))
        if self.capture_content and e.items:
            span.set_attribute(Kit.TOOL_ITEMS, json.dumps(e.items, default=str))
        self._end(o, e.at)

    # ------------------------------------------------------------------ span events

    def _point(self, e: Event) -> None:
        attrs: dict[str, Any] = {}
        if isinstance(e, ApprovalRequested):
            attrs[GenAI.TOOL_CALL_ID] = [r["call_id"] for r in e.requests]
            attrs[GenAI.TOOL_NAME] = [r["tool"] for r in e.requests]
            if self.capture_content:
                args = {r["call_id"]: r["arguments"] for r in e.requests}
                self._args.setdefault(e.invocation_id, {}).update(args)
                attrs[Kit.ARGUMENTS] = json.dumps(args, default=str)
        elif isinstance(e, ApprovalDecided):
            attrs[GenAI.TOOL_CALL_ID] = [d["call_id"] for d in e.decisions]
            attrs[Kit.TOOL_APPROVED] = [bool(d["approved"]) for d in e.decisions]
            if self.capture_content:
                attrs[Kit.REASONS] = [str(d.get("reason") or "") for d in e.decisions]
        elif isinstance(e, BudgetTripped):
            attrs = {
                "kit.budget.kind": e.trip.kind.value,
                "kit.budget.scope": e.trip.scope,
                "kit.budget.limit": float(e.trip.limit),
                "kit.budget.used": float(e.trip.used),
                "kit.budget.where": e.where,
            }
        elif isinstance(e, LoopDetected):
            attrs = {
                "kit.loop.kind": e.kind,
                "kit.loop.tools": e.tools,
                "kit.loop.repeats": e.repeats,
                "kit.loop.period": e.period,
                "kit.loop.action": e.action,
            }
        elif isinstance(e, RepairApplied):
            attrs = {
                "kit.repair.reason": e.reason,
                "kit.repair.actions": [str(a.get("kind")) for a in e.actions],
            }
        elif isinstance(e, ModelStreamRestarted):
            attrs = {"kit.stream.restart_reason": e.reason}
            if e.span_id in self._open:
                self._open[e.span_id].parts.clear()
        target = self._open.get(e.span_id) or self._run(e)
        target.span.add_event(EVENT_PREFIX + e.type, attrs, _ns(e.at))

    # ------------------------------------------------------------------ plumbing

    def _reference(self, e: Event, span_id: str) -> Context:
        """A context whose parent is the span with this envelope id (it need not exist
        in this process: the id is derived)."""
        ctx = SpanContext(
            trace_id=trace_id_for(e.run_id),
            span_id=span_id_for(span_id),
            is_remote=True,
            trace_flags=trace.TraceFlags(trace.TraceFlags.SAMPLED),
        )
        return trace.set_span_in_context(NonRecordingSpan(ctx), Context())

    def _parent(self, e: Event) -> Context:
        p = e.parent_span_id
        if p is None:
            return Context()  # a root span (not the caller's current span)
        if p in self._open:
            return trace.set_span_in_context(self._open[p].span, Context())
        if _is_run(e, p):
            return trace.set_span_in_context(self._run(e).span, Context())
        return self._reference(e, p)

    def _start(
        self,
        e: Event,
        kind: str,
        name: str,
        attributes: dict[str, Any],
        *,
        planned: int | None = None,
        parent: Context | None = None,
        key: str | None = None,
        span_kind: SpanKind = SpanKind.INTERNAL,
        start_ns: int | None = None,
    ) -> _Open:
        ctx = parent if parent is not None else self._parent(e)
        common: dict[str, Any] = {Kit.RUN_ID: e.run_id, Kit.INVOCATION_ID: e.invocation_id}
        if e.stage is not None:
            common[Kit.STAGE] = e.stage
        if planned in self._used:  # the same container again (a step re-run after a failure)
            planned = None
        if planned is not None:
            self._used.add(planned)
        token = _PLANNED.set((trace_id_for(e.run_id), planned))
        try:
            span = self._tracer.start_span(
                name,
                context=ctx,
                kind=span_kind,
                attributes={**common, **attributes},
                start_time=start_ns if start_ns is not None else _ns(e.at),
            )
        finally:
            _PLANNED.reset(token)
        o = _Open(span=span, key=key or e.span_id, invocation_id=e.invocation_id, kind=kind)
        self._open[o.key] = o
        return o

    def _end(self, o: _Open, at: datetime) -> None:
        o.span.end(end_time=_ns(at))
        self._open.pop(o.key, None)

    def _of(self, inv: str) -> list[_Open]:
        return [o for o in self._open.values() if o.invocation_id == inv]

    def _close_children(self, inv: str, at: datetime) -> None:
        for o in self._of(inv):
            if o.kind != "run":
                self._end(o, at)

    def _run_span_of(self, inv: str) -> Span:
        o = self._open.get(inv)
        return o.span if o is not None else trace.INVALID_SPAN


# =========================================================================== export

DEFAULT_TRACE_FILE = Path("runs/traces.jsonl")
"""Where :func:`tracer_provider` writes spans when no OTLP endpoint is configured."""

_OTLP_ENDPOINT_VARS = ("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_EXPORTER_OTLP_ENDPOINT")


class JsonlSpanExporter(SpanExporter):
    """Appends each finished span as one JSON line (the SDK's ``ReadableSpan.to_json``)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines = "".join(s.to_json(indent=None) + "\n" for s in spans)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(lines)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


def span_exporter_from_env(path: str | Path = DEFAULT_TRACE_FILE) -> SpanExporter:
    """OTLP over HTTP when ``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`` or
    ``OTEL_EXPORTER_OTLP_ENDPOINT`` is set (the exporter reads the standard
    ``OTEL_EXPORTER_OTLP_*`` variables itself: endpoint, headers, timeout, compression),
    else a JSON-lines file at ``path``."""
    if any(os.environ.get(v) for v in _OTLP_ENDPOINT_VARS):
        # imported here: kit.runtime stays importable without loading the HTTP stack
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        return OTLPSpanExporter()
    return JsonlSpanExporter(path)


def tracer_provider(
    *,
    exporter: SpanExporter | None = None,
    path: str | Path = DEFAULT_TRACE_FILE,
    service_name: str = "showrunner",
) -> TracerProvider:
    """A tracer provider for :class:`TracingSink` (deterministic ids) exporting to
    ``exporter``, default :func:`span_exporter_from_env`. The OTLP exporter goes through a
    batch processor (call ``shutdown()`` before exit to flush it); the JSON-lines file and
    an explicit ``exporter`` get every span as it ends."""
    batch = False
    if exporter is None:
        exporter = span_exporter_from_env(path)
        batch = not isinstance(exporter, JsonlSpanExporter)
    provider = TracerProvider(
        resource=Resource.create({"service.name": service_name}),
        id_generator=EventIdGenerator(),
    )
    processor = BatchSpanProcessor(exporter) if batch else SimpleSpanProcessor(exporter)
    provider.add_span_processor(processor)
    return provider


# =========================================================================== local view


@dataclass(frozen=True)
class SpanRecord:
    """A finished span, from memory or from the JSON-lines file."""

    name: str
    trace_id: str
    span_id: str
    parent_id: str | None
    start_ns: int
    end_ns: int
    status: str
    status_message: str
    attributes: Mapping[str, Any]
    events: tuple[str, ...]

    @classmethod
    def of(cls, span: ReadableSpan | SpanRecord) -> SpanRecord:
        if isinstance(span, SpanRecord):
            return span
        return cls.from_json(json.loads(span.to_json(indent=None)))

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> SpanRecord:
        def ns(iso: str) -> int:
            at = datetime.fromisoformat(iso.replace("Z", "+00:00"))
            return int(at.timestamp() * 1_000_000) * 1000

        status = data.get("status") or {}
        return cls(
            name=data["name"],
            trace_id=data["context"]["trace_id"],
            span_id=data["context"]["span_id"],
            parent_id=data.get("parent_id"),
            start_ns=ns(data["start_time"]),
            end_ns=ns(data["end_time"]),
            status=status.get("status_code", "UNSET"),
            status_message=status.get("description", ""),
            attributes=dict(data.get("attributes") or {}),
            events=tuple(ev["name"] for ev in data.get("events") or []),
        )


def read_spans_jsonl(path: str | Path) -> list[SpanRecord]:
    """The spans :class:`JsonlSpanExporter` wrote."""
    with Path(path).open(encoding="utf-8") as fh:
        return [SpanRecord.from_json(json.loads(line)) for line in fh if line.strip()]


def render_trace(spans: Iterable[ReadableSpan | SpanRecord], *, run_id: str | None = None) -> str:
    """The spans as indented trees, one per trace: name, duration, model, tokens, cost
    (an agent's cost includes its model calls and sub-agents) and status."""
    records = [SpanRecord.of(s) for s in spans]
    if run_id is not None:
        tid = f"0x{trace_id_for(run_id):032x}"
        records = [r for r in records if r.trace_id == tid]
    ids = {r.span_id for r in records}
    children: dict[str | None, list[SpanRecord]] = {}
    for r in records:
        parent = r.parent_id if r.parent_id in ids else None
        children.setdefault(parent, []).append(r)
    for group in children.values():
        group.sort(key=lambda r: (r.start_ns, r.name))

    def cost(r: SpanRecord) -> float:
        own = float(r.attributes.get(Kit.COST_USD, 0.0))
        return own + sum(cost(c) for c in children.get(r.span_id, []))

    lines: list[str] = []

    def walk(r: SpanRecord, depth: int) -> None:
        a = r.attributes
        cols = [f"{'  ' * depth}{r.name}", f"{(r.end_ns - r.start_ns) / 1e9:.3f}s"]
        if a.get(GenAI.OPERATION) == OP_CHAT:
            cols.append(str(a.get(GenAI.RESPONSE_MODEL, a.get(GenAI.REQUEST_MODEL, ""))))
        if GenAI.INPUT_TOKENS in a:
            cols.append(f"tokens {a[GenAI.INPUT_TOKENS]} in / {a.get(GenAI.OUTPUT_TOKENS, 0)} out")
        total = cost(r)
        if total or Kit.COST_USD in a:
            cols.append(f"${total:.6f}")
        if r.status == "ERROR":
            cols.append(f"ERROR {r.status_message}")
        elif Kit.STOP_REASON in a:
            cols.append(str(a[Kit.STOP_REASON]))
        if a.get(Kit.PAUSED):
            cols.append("paused")
        if a.get(Kit.RESUMED):
            cols.append("resumed")
        if r.parent_id is not None and r.parent_id not in ids:
            cols.append(f"(parent {r.parent_id} not in this export)")
        if r.events:
            cols.append("[" + ", ".join(n.removeprefix(EVENT_PREFIX) for n in r.events) + "]")
        lines.append("  ".join(cols))
        for c in children.get(r.span_id, []):
            walk(c, depth + 1)

    by_trace: dict[str, list[SpanRecord]] = {}
    for r in children.get(None, []):
        by_trace.setdefault(r.trace_id, []).append(r)
    for tid, roots in by_trace.items():
        run = roots[0].attributes.get(Kit.RUN_ID, "?")
        spent = sum(cost(r) for r in roots)
        lines.append(f"trace {tid}  run {run}  ${spent:.6f}")
        for r in roots:
            walk(r, 1)
    return "\n".join(lines)
