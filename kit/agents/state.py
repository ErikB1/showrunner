"""The agent graph's state: checkpointable, JSON-only, replay-safe.

Why JSON-only
-------------
Every channel holds plain JSON values (dicts, lists, strings, numbers): Pydantic models
are dumped with ``model_dump(mode="json")`` on write and validated on read. The state
therefore survives any checkpoint serializer unchanged (LangGraph's msgpack serializer
in its strict mode, which refuses unregistered classes; the Postgres checkpointer
of the pipeline) and needs no class allowlist. The cost, re-validating the history at each
step, is small next to a model call.

Why stored messages
-------------------
The conversation is kept as :class:`~kit.messages.StoredMessage` s (the "stored view"):
canonical blocks with ``provider`` / ``raw`` kept (so reasoning signatures replay after a
resume), plus a stable ``id``, timestamp, agent / stage labels and a usage link (the
provider request id). The model view (``to_model``) is derived for every request, which
is also where the history-transform seam (compaction, later) applies, and the API view
(``to_api``) is what a UI gets. The stable ids make the ``messages`` reducer an
*upsert*: a step that re-executes (after an interrupt or a crash) writes the same ids
again instead of appending duplicates.

Reducers and re-execution
-------------------------
LangGraph applies a step's writes once, when the step finishes; a step that pauses
(``interrupt()``) or crashes writes nothing and runs again from the start. Every channel
except ``messages`` is last-value: each step writes values computed from the state it
read (``turns = turns + 1`` is computed, not accumulated by a reducer), so a re-executed
step can never double-count. ``messages`` upserts by id (see above); writing
``{"replace": [...]}`` replaces the whole list (used by repairs).

Channels
--------
All channels are prefixed ``agent_`` (subgraph embedding, see :class:`AgentState`).

=========================  ============================================================
``agent_inbox`` / ``_start``  graph input: new user messages and the new invocation's
                           :class:`~kit.runtime.RunInfo`; consumed (cleared) by ``begin``
``agent_messages``         the conversation (stored view), across runs of a thread
``agent_run``              :class:`~kit.runtime.RunInfo` of the current invocation
``agent_turns``            model calls completed in this invocation
``agent_usage``            summed :class:`~kit.llm.types.Usage` of the accepted responses
``agent_budget``           :class:`~kit.runtime.BudgetSnapshot` of the agent's scope
``agent_event_seq``        next event sequence number (see ``kit.runtime.events``)
``agent_batch``            :class:`kit.tools.ToolStepState` of the tool batch in progress
                           (None between batches): decisions, finished calls, markers
``agent_loop``             :class:`LoopState`: per-turn call observations, nudges given
``agent_truncations``      consecutive ``max_tokens`` responses with tool calls
``agent_items``            application items produced by tools (JSON, never in context)
``agent_stop``             :class:`~kit.runtime.StopInfo` once the invocation stopped
``agent_output``           the parsed structured output (JSON) of a completed run
``agent_context``          :class:`kit.context.ContextState` of the thread: cleared tool
                           results, compacted messages and their summary, the token
                           count's correction (kept across runs of the thread)
=========================  ============================================================
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "AgentState",
    "LoopState",
    "merge_messages",
]


def merge_messages(left: list[dict[str, Any]] | None, right: Any) -> list[dict[str, Any]]:
    """Upsert stored messages by ``id`` (``{"replace": [...]}`` replaces the list)."""
    if isinstance(right, dict) and "replace" in right:
        return list(right["replace"])
    out = list(left or [])
    index = {m["id"]: i for i, m in enumerate(out)}
    for m in right or []:
        i = index.get(m["id"])
        if i is None:
            index[m["id"]] = len(out)
            out.append(m)
        else:
            out[i] = m
    return out


class AgentState(TypedDict, total=False):
    """Channels are prefixed ``agent_`` so the graph can be embedded as a subgraph in a
    parent whose own state uses common names (``messages``, ``usage``, ``stop``...)."""

    agent_inbox: list[dict[str, Any]]
    agent_start: dict[str, Any] | None
    agent_messages: Annotated[list[dict[str, Any]], merge_messages]
    agent_run: dict[str, Any]
    agent_turns: int
    agent_usage: dict[str, Any]
    agent_budget: dict[str, Any] | None
    agent_event_seq: int
    agent_batch: dict[str, Any] | None
    agent_loop: dict[str, Any]
    agent_truncations: int
    agent_items: list[Any]
    agent_stop: dict[str, Any] | None
    agent_output: Any
    agent_context: dict[str, Any] | None


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoopState(_M):
    nudges: int = 0
    history: list[list[tuple[str, str, str | None]]] = Field(default_factory=list)
