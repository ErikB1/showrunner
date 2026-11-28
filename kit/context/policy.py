"""Context management for the agent loop: tool-result clearing and compaction.

An agent with ``Agent(context_policy=ContextPolicy(...))`` counts the tokens of every
request before it is sent (:mod:`kit.context.tokens`). When the estimate passes
``threshold`` of the **input budget** (the model's context window minus the output tokens
the request reserves), the loop edits the context in two stages, aiming below ``target``
of the budget (lower than the threshold, so the next edit is several turns away instead
of one turn: every edit invalidates a provider's prompt cache from the edited message on):

1. **Clear old tool results.** Every tool result except those of the
   ``keep_tool_results`` most recent tool messages is replaced by a short stub naming the
   tool and the size of what was removed (:func:`clear_stub`). The call and its result
   message stay where they are, so a call is never separated from its result.
2. **Compact**, if the estimate is still over the target and a compaction (estimated with
   a summary of half ``summary_max_tokens``) would get it under the target, or (still over
   the threshold) under the threshold, or (over the input budget) into the budget: older
   messages are replaced by a summary written by **one**
   model call (the agent's own model; ledger label ``call_purpose=context_compaction``;
   its tokens and dollars count against the agent's budget like any call). The
   summariser reads the **original** messages, cleared tool results included (each cut to
   1,500 characters, shorter if its request would not fit the window), plus the previous
   summary (a rolling summary). Never compacted: the system prompt (a separate field,
   never touched), the latest user message, and the ``keep_turns`` most recent assistant
   turns with their tool results (the turns the model is still working on). A summary
   cut at its output limit is kept (marked); after two failed summary calls (error or no
   text) the thread is only cleared, never compacted again.

What is stored
--------------
The edits are **not** applied to the conversation record. :class:`ContextState` (the
agent's ``agent_context`` channel, JSON, checkpointed) lists the cleared tool messages,
the compacted messages and the summary; :func:`apply_context` derives the model view from
the full stored history and that state. So the stored view (UI, API, audit) keeps every
original message, a compaction committed before a kill is not redone (or billed again)
on resume, and the model view is a pure function of the checkpoint.

Cache-stable prefix
-------------------
The system prompt and the tool list are frozen when the agent is built (tools in name
order), so they are identical byte for byte on every turn. Between context edits the
model view is append-only, so a provider's prefix cache keeps hitting. An edit changes
the view from the first edited message on: clearing leaves every message before the
oldest cleared result unchanged; compaction replaces the start of the conversation with
the summary (only the system prompt and tools stay cached). Every edit clears or compacts
everything eligible at once and aims below the target, so with tool results small next to
the window an edit comes once every few turns. When the turns that are always kept are
themselves near the threshold (tool results of a large share of the window), clearing
happens on most turns (no call, but a cache miss from the cleared result on) and a
compaction only when it gets the request under the threshold or into the window.

Layout after a compaction: ``[summary + latest user message (merged into one user
message when the latest user message is the first one kept), assistant/tool turns kept
...]``. Conversations stay valid (``Request.conversation_problems``): a summary always
precedes an assistant turn or merges into a user message.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field

from kit.context.tokens import CharEstimate, TokenCounter
from kit.llm.types import Message, Role, TextBlock, ToolCallBlock, dumps_json
from kit.messages import StoredMessage, StoredToolResult

__all__ = [
    "COMPACTION_PURPOSE",
    "DEFAULT_SUMMARY_SYSTEM",
    "MAX_SUMMARY_FAILURES",
    "MIN_RESULT_CHARS",
    "RESULT_CHARS",
    "SUMMARY_ID",
    "ContextPolicy",
    "ContextState",
    "apply_context",
    "clear_stub",
    "clearable",
    "compactable",
    "render_transcript",
    "summary_request_text",
]

COMPACTION_PURPOSE = "context_compaction"
"""Ledger label ``call_purpose`` of the summary call."""

SUMMARY_ID = "context-summary"
"""Id of the synthetic summary message (when it is not merged into a user message)."""

DEFAULT_SUMMARY_SYSTEM = (
    "You compress the earlier part of an agent's conversation so the agent can continue "
    "its task with less context. Write a concise summary in plain prose or short bullet "
    "points: the facts and numbers found so far (exactly, with units), which tools were "
    "called with which arguments and what they returned, decisions made, and what is "
    "still open. Do not invent anything. Do not address the user. Output only the summary."
)

RESULT_CHARS = 1500
"""Characters of one tool result shown to the summariser (the rest is cut); halved, down
to :data:`MIN_RESULT_CHARS`, while the summariser's request does not fit its window."""
MIN_RESULT_CHARS = 200
MAX_SUMMARY_FAILURES = 2
"""Summary calls that may fail (error or empty answer) on a thread before the loop stops
compacting it (it still clears tool results)."""


@dataclass(frozen=True)
class ContextPolicy:
    """When and how the loop edits the context (see the module docstring)."""

    threshold: float = 0.75
    """Fraction of the input budget (context window minus reserved output tokens) at which
    clearing, then compaction, starts."""
    target: float = 0.5
    """Fraction of the input budget an edit aims below: clearing alone if that gets
    there, else compaction too."""
    keep_tool_results: int = 2
    """The most recent tool messages whose results are never cleared."""
    keep_turns: int = 2
    """The most recent assistant turns (with their tool results) never compacted."""
    compact: bool = True
    """False: clear tool results only."""
    summary_max_tokens: int = 512
    """Output budget of the summary call."""
    summary_system: str = DEFAULT_SUMMARY_SYSTEM
    counter: TokenCounter = field(default_factory=CharEstimate)
    context_window: int | None = None
    """Override of the model's declared window (None: ``model.capabilities``)."""

    def __post_init__(self) -> None:
        if not 0 < self.target <= self.threshold <= 1:
            raise ValueError("need 0 < target <= threshold <= 1")
        if self.keep_tool_results < 0 or self.keep_turns < 1:
            raise ValueError("keep_tool_results must be >= 0 and keep_turns >= 1")
        if self.summary_max_tokens < 1:
            raise ValueError("summary_max_tokens must be >= 1")

    def trigger(self, window: int, reserved_output: int) -> int:
        """The estimated input tokens above which the context is edited."""
        return max(1, int(self.threshold * max(1, window - reserved_output)))

    def goal(self, window: int, reserved_output: int) -> int:
        """The estimated input tokens an edit aims below."""
        return max(1, int(self.target * max(1, window - reserved_output)))


class ContextState(BaseModel):
    """The context edits of a thread (checkpointed as JSON in ``agent_context``)."""

    model_config = ConfigDict(extra="forbid")

    cleared: list[str] = Field(default_factory=list)
    """Ids of tool messages whose results are shown as stubs."""
    compacted: list[str] = Field(default_factory=list)
    """Ids of messages replaced by ``summary``."""
    summary: str | None = None
    ratio: float | None = None
    """Token-count correction: reported / estimated input tokens of the last call."""
    clearings: int = 0
    compactions: int = 0
    summary_failures: int = 0


def clear_stub(result: StoredToolResult) -> str:
    chars = sum(len(c.text) for c in result.content if isinstance(c, TextBlock))
    images = sum(1 for c in result.content if not isinstance(c, TextBlock))
    size = f"{chars} characters" + (f", {images} image(s)" if images else "")
    return (
        f"[result of {result.name or 'the tool'} cleared to save context ({size}); "
        "call the tool again if you need it]"
    )


def _cleared(message: StoredMessage) -> StoredMessage:
    content = [
        StoredToolResult(
            tool_call_id=b.tool_call_id,
            name=b.name,
            content=[TextBlock(text=clear_stub(b))],
            is_error=b.is_error,
            provider=b.provider,
        )
        if isinstance(b, StoredToolResult)
        else b
        for b in message.content
    ]
    return message.model_copy(update={"content": content})


def apply_context(messages: Sequence[StoredMessage], state: ContextState) -> list[StoredMessage]:
    """The stored history as the model sees it: compacted messages replaced by the summary,
    cleared tool results by stubs. Pure; the input is not changed."""
    compacted = set(state.compacted)
    cleared = set(state.cleared)
    out = [_cleared(m) if m.id in cleared else m for m in messages if m.id not in compacted]
    if state.summary is None or not compacted:
        return out
    text = TextBlock(text=f"[Summary of the earlier conversation]\n{state.summary}")
    first = out[0] if out else None
    if first is not None and first.role is Role.USER:
        return [first.model_copy(update={"content": [text, *first.content]}), *out[1:]]
    created = first.created_at if first is not None else messages[0].created_at
    summary = StoredMessage(id=SUMMARY_ID, role=Role.USER, content=[text], created_at=created)
    return [summary, *out]


def _live(messages: Sequence[StoredMessage], state: ContextState) -> list[StoredMessage]:
    compacted = set(state.compacted)
    return [m for m in messages if m.id not in compacted]


def clearable(
    messages: Sequence[StoredMessage], state: ContextState, policy: ContextPolicy
) -> list[str]:
    """Tool messages that may be cleared now: not compacted, not cleared yet, not among
    the ``keep_tool_results`` most recent, and larger than their stub."""
    tools = [m for m in _live(messages, state) if m.role is Role.TOOL]
    keep = policy.keep_tool_results
    older = tools[: len(tools) - keep] if keep else tools
    done = set(state.cleared)
    out: list[str] = []
    for m in older:
        if m.id in done:
            continue
        results = [b for b in m.content if isinstance(b, StoredToolResult)]
        size = sum(
            len(c.text) if isinstance(c, TextBlock) else 1 for b in results for c in b.content
        )
        if size > sum(len(clear_stub(b)) for b in results):
            out.append(m.id)
    return out


def compactable(
    messages: Sequence[StoredMessage], state: ContextState, policy: ContextPolicy
) -> list[str]:
    """Messages a compaction may replace now: everything before the ``keep_turns``-th most
    recent assistant turn, except the latest user message. The cut is always just before
    an assistant message, so no tool call is separated from its result."""
    live = _live(messages, state)
    assistants = [i for i, m in enumerate(live) if m.role is Role.ASSISTANT]
    if len(assistants) <= policy.keep_turns:
        return []
    cut = assistants[-policy.keep_turns]
    users = [i for i, m in enumerate(live) if m.role is Role.USER]
    latest = users[-1] if users else -1
    return [m.id for i, m in enumerate(live[:cut]) if i != latest]


def _clip(text: str, limit: int) -> str:
    return (
        text if len(text) <= limit else f"{text[:limit]} [... {len(text) - limit} more characters]"
    )


def render_transcript(messages: Sequence[Message], *, result_chars: int = RESULT_CHARS) -> str:
    """A plain-text transcript for the summariser (tool results cut to ``result_chars``)."""
    lines: list[str] = []
    for m in messages:
        for b in m.content:
            if isinstance(b, TextBlock) and b.text.strip():
                lines.append(f"[{m.role.value}] {b.text.strip()}")
            elif isinstance(b, ToolCallBlock):
                lines.append(f"[assistant called] {b.name}({dumps_json(b.arguments)})")
        for r in m.tool_results:
            flag = " (error)" if r.is_error else ""
            lines.append(f"[result of {r.name or 'tool'}{flag}] {_clip(r.text, result_chars)}")
    return "\n".join(lines)


def summary_request_text(previous: str | None, transcript: str, max_chars: int) -> str:
    """The summariser's user message: the earlier summary (if any) and the transcript,
    whose oldest part is dropped to fit ``max_chars``."""
    if len(transcript) > max_chars:
        transcript = "[... earlier part omitted]\n" + transcript[len(transcript) - max_chars :]
    head = f"Summary so far:\n{previous}\n\n" if previous else ""
    return f"{head}Conversation to add to the summary:\n{transcript}"
