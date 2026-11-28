"""Run context: who is running, under which labels, inside which parent.

Kept explicit and small. A :class:`RunContext` is passed to ``AgentApp.run()`` /
``stream()`` / ``resume()``:

* **labels** (persisted with the run): ``run_id`` (the ledger's run label; a pipeline
  run, shared by every agent in it), ``stage`` and free-form ``labels``. The agent puts
  ``run_id`` / ``stage`` / ``agent`` / ``invocation_id`` (+ ``labels``) into every
  ``Request.metadata``, which is where the cost ledger reads its attribution labels, and
  into every event envelope.
* **live objects** (process-local, never checkpointed; pass them again on resume): event
  sinks, the parent's budget scope, and the hook forwarding events to a parent agent.

Nesting
-------
While an agent's tools node runs a batch, it publishes a :class:`ParentLink` in a context
variable. An agent started from inside one of those tools without an explicit context
(agent-as-tool) inherits from it: same ``run_id`` / ``stage``, ``parent_invocation_id``
and ``parent_span_id`` pointing at the parent's tools span (so events form one tree),
the parent's budget scope as its budget parent (so its turns / tokens count toward the
parent's ceilings), and event forwarding to the parent (so its events reach the parent's
sinks and LangGraph stream once). The nested run is otherwise isolated: its own thread,
its own conversation, its own executor.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from kit.runtime.budgets import BudgetScope
from kit.runtime.events import Event, EventSink

__all__ = [
    "ParentLink",
    "RunContext",
    "RunInfo",
    "current_parent",
    "new_id",
    "parent_scope",
]


def new_id(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:16]}"


@dataclass(frozen=True)
class ParentLink:
    """What a nested agent inherits from the agent whose tool started it."""

    run_id: str
    stage: str | None
    invocation_id: str
    root_invocation_id: str
    span_id: str
    depth: int
    labels: Mapping[str, str] = field(default_factory=dict)
    budget: BudgetScope | None = None
    forward: Callable[[Event], None] | None = None


_PARENT: ContextVar[ParentLink | None] = ContextVar("kit_agent_parent", default=None)


def current_parent() -> ParentLink | None:
    """The agent tool batch this code runs inside, if any."""
    return _PARENT.get()


@contextmanager
def parent_scope(link: ParentLink) -> Iterator[None]:
    token = _PARENT.set(link)
    try:
        yield
    finally:
        _PARENT.reset(token)


@dataclass(frozen=True)
class RunContext:
    """Labels and live objects for one agent run (see the module docstring)."""

    run_id: str | None = None
    """Ledger run label; default: inherited from the parent agent, else a new id."""
    stage: str | None = None
    labels: Mapping[str, str] = field(default_factory=dict)
    sinks: Sequence[EventSink] = ()
    """Extra sinks for this run (in addition to the agent's own)."""
    budget_parent: BudgetScope | None = None
    parent: ParentLink | None = None
    """Explicit parent; default: :func:`current_parent`."""
    inherit_parent: bool = True
    """Set False to start a root run even inside another agent's tool."""


class RunInfo(BaseModel):
    """The persisted identity of one agent invocation (part of the graph state)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    invocation_id: str
    run_id: str
    agent: str
    stage: str | None = None
    root_invocation_id: str
    parent_invocation_id: str | None = None
    parent_span_id: str | None = None
    depth: int = 0
    labels: dict[str, str] = Field(default_factory=dict)

    def metadata(self) -> dict[str, str]:
        """``Request.metadata``: the ledger's labels plus the invocation id."""
        md = {**self.labels, "run_id": self.run_id, "agent": self.agent}
        md["invocation_id"] = self.invocation_id
        md["root_invocation_id"] = self.root_invocation_id
        if self.stage is not None:
            md["stage"] = self.stage
        return md

    def envelope(self) -> dict[str, Any]:
        """Event envelope fields (everything but seq / span / time)."""
        return {
            "run_id": self.run_id,
            "invocation_id": self.invocation_id,
            "root_invocation_id": self.root_invocation_id,
            "parent_invocation_id": self.parent_invocation_id,
            "agent": self.agent,
            "stage": self.stage,
        }

    @property
    def span_id(self) -> str:
        return self.invocation_id

    @classmethod
    def create(
        cls, *, agent: str, context: RunContext | None, parent: ParentLink | None
    ) -> RunInfo:
        ctx = context or RunContext()
        invocation_id = new_id("inv-")
        if parent is not None:
            return cls(
                invocation_id=invocation_id,
                run_id=ctx.run_id or parent.run_id,
                agent=agent,
                stage=ctx.stage if ctx.stage is not None else parent.stage,
                root_invocation_id=parent.root_invocation_id,
                parent_invocation_id=parent.invocation_id,
                parent_span_id=parent.span_id,
                depth=parent.depth + 1,
                labels={**parent.labels, **ctx.labels},
            )
        return cls(
            invocation_id=invocation_id,
            run_id=ctx.run_id or new_id("run-"),
            agent=agent,
            stage=ctx.stage,
            root_invocation_id=invocation_id,
            labels=dict(ctx.labels),
        )
