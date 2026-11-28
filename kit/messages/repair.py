"""Dangling-tool-call repair: make a damaged history acceptable to a provider again.

Histories get damaged when a turn is cut short: the process is killed between
the assistant message and its tool results (possibly *after* the tools ran), an
interrupt pauses mid-batch, a response stops at ``max_tokens`` with tool calls
pending (possibly with truncated, unparseable arguments), results are written
twice, land after a user interjection, or answer calls that no longer exist.
:func:`repair_tool_calls` returns a history that passes
:meth:`Request.validate_conversation` whenever that is fixable, plus a list of
what it changed.

Rules
-----
* **A real result is never discarded** while it can answer a call: results are
  matched to calls by ``tool_call_id``, first among the tool messages after the
  call and before the next assistant turn with tool calls (results split over
  several tool messages are **merged**; results that arrived after a user or
  assistant message are **relocated** right after their call), then anywhere
  else in the history. Results are put in call order. Only results that match
  no call (**orphans**) and second results for an already answered call
  (**duplicates**, the first one wins) are dropped.
* A call left without a result gets a **synthesised** ``is_error`` result. The
  repair cannot know whether the tool ran (the process may have died after the
  side effect and before saving the result), so the text never claims it did
  not: "no result was recorded; it may or may not have executed". Pass
  ``side_effects=`` (a mapping or a function from tool name to side-effect class,
  e.g. ``toolset.side_effect_of``) to word it by side-effect class: read-only
  tools are safe to call again; for others the model is told to check whether
  the effect happened before repeating it.
  Exception: a call whose arguments were truncated / not valid JSON
  (``ToolCallBlock.invalid_arguments`` set; the canonical types do represent
  this) can never have been executed by the kit's executor, and says so.
* Empty text blocks are removed (providers reject them); user / assistant
  messages left without content are dropped; a second tool call with an id
  already used in the same assistant message is dropped; tool messages with no
  matching call are dropped.

What it cannot fix it reports instead of hiding: if the repaired history still
fails :meth:`Request.conversation_problems` (e.g. it does not start with a user
message, or is empty), each problem is listed as an ``unrepaired`` action and
in :attr:`RepairResult.unrepaired`.

Guarantees: the input is never mutated; the function is idempotent
(``repair(repair(h).messages)`` changes nothing); messages that need no change
are returned as the same objects.

``close_trailing_calls=False`` leaves the calls of a *final* assistant message
with no results at all unanswered (and untouched), for callers that are about to
execute them, e.g. resuming a run whose last turn was persisted before its
tools ran.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from kit.llm.types import (
    Message,
    Request,
    Role,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    drop_empty_text,
)

__all__ = [
    "NO_RESULT_READ_TEXT",
    "NO_RESULT_SIDE_EFFECT_TEXT",
    "NO_RESULT_TEXT",
    "TRUNCATED_ARGS_TEXT",
    "RepairAction",
    "RepairResult",
    "SideEffectLookup",
    "repair_tool_calls",
]

NO_RESULT_TEXT = (
    "No result was recorded for this call to {name!r} (the turn was interrupted); it may "
    "or may not have executed. Check whether it took effect before repeating it."
)
NO_RESULT_READ_TEXT = (
    "No result was recorded for this call to {name!r} (the turn was interrupted). It is "
    "read-only, so it is safe to call it again if you still need it."
)
NO_RESULT_SIDE_EFFECT_TEXT = (
    "No result was recorded for this call to {name!r} (the turn was interrupted); it may "
    "or may not have executed. It has side effects ({side_effect}): check whether it took "
    "effect before calling it again."
)
TRUNCATED_ARGS_TEXT = (
    "Tool call {name!r} was not executed: its arguments were incomplete or not valid JSON "
    "(the response was probably cut off). Call the tool again with complete arguments."
)

SideEffectLookup = Mapping[str, str] | Callable[[str], str | None]
"""Tool name → side-effect class (``"read"``, ``"write"``, ``"spend"``,
``"irreversible"``; :class:`kit.tools.SideEffect` values compare equal), None if unknown.
Pass ``toolset.side_effect_of``. A plain lookup keeps ``kit.messages`` independent of
``kit.tools``."""

RepairKind = Literal[
    "synthesized_result",
    "relocated_result",
    "merged_tool_messages",
    "reordered_results",
    "dropped_orphan_result",
    "dropped_duplicate_result",
    "dropped_orphan_tool_message",
    "dropped_duplicate_call",
    "dropped_empty_text",
    "dropped_empty_message",
    "unrepaired",
]


@dataclass(frozen=True)
class RepairAction:
    kind: RepairKind
    message_index: int
    """Index in the *input* history of the message concerned (-1: the whole history)."""
    tool_call_id: str | None = None
    detail: str = ""


@dataclass(frozen=True)
class RepairResult:
    messages: list[Message]
    actions: list[RepairAction] = field(default_factory=lambda: [])

    @property
    def changed(self) -> bool:
        """Whether the history was modified."""
        return any(a.kind != "unrepaired" for a in self.actions)

    @property
    def unrepaired(self) -> list[str]:
        """Problems the repair could not fix (empty if the result is a valid conversation)."""
        return [a.detail for a in self.actions if a.kind == "unrepaired"]


def _side_effect(lookup: SideEffectLookup | None, name: str) -> str | None:
    if lookup is None:
        return None
    value = lookup.get(name) if isinstance(lookup, Mapping) else lookup(name)
    return str(value) if value is not None else None


def _synthesise(call: ToolCallBlock, lookup: SideEffectLookup | None) -> ToolResultBlock:
    if call.invalid_arguments is not None:
        text = TRUNCATED_ARGS_TEXT.format(name=call.name)
    else:
        effect = _side_effect(lookup, call.name)
        if effect is None:
            text = NO_RESULT_TEXT.format(name=call.name)
        elif effect == "read":
            text = NO_RESULT_READ_TEXT.format(name=call.name)
        else:
            text = NO_RESULT_SIDE_EFFECT_TEXT.format(name=call.name, side_effect=effect)
    return ToolResultBlock(
        tool_call_id=call.id, name=call.name, content=[TextBlock(text=text)], is_error=True
    )


@dataclass
class _Result:
    origin: int  # input index of its tool message
    block: ToolResultBlock
    used: bool = False


def repair_tool_calls(
    messages: Sequence[Message],
    *,
    close_trailing_calls: bool = True,
    side_effects: SideEffectLookup | None = None,
) -> RepairResult:
    """Repair tool-call pairing in ``messages`` (see the module docstring)."""
    actions: list[RepairAction] = []

    # 1. Normalise single messages: empty text blocks, empty messages, duplicate call ids.
    kept: list[tuple[int, Message]] = []
    for i, msg in enumerate(messages):
        cleaned = drop_empty_text(msg)
        if cleaned is not msg:
            actions.append(RepairAction("dropped_empty_text", i, detail=msg.role.value))
        if msg.role is not Role.TOOL and not cleaned.content:
            actions.append(RepairAction("dropped_empty_message", i, detail=msg.role.value))
            continue
        if cleaned.role is Role.ASSISTANT and cleaned.tool_calls:
            seen: set[str] = set()
            blocks = []
            for block in cleaned.content:
                if isinstance(block, ToolCallBlock):
                    if block.id in seen:
                        actions.append(RepairAction("dropped_duplicate_call", i, block.id))
                        continue
                    seen.add(block.id)
                blocks.append(block)
            if len(blocks) != len(cleaned.content):
                cleaned = cleaned.model_copy(update={"content": blocks})
        kept.append((i, cleaned))

    # 2. Locate assistant turns with calls and every result.
    turns = [k for k, (_, m) in enumerate(kept) if m.role is Role.ASSISTANT and m.tool_calls]
    results: list[_Result] = [
        _Result(origin=i, block=r) for i, m in kept if m.role is Role.TOOL for r in m.tool_results
    ]
    by_message: dict[int, list[_Result]] = {}
    for r in results:
        by_message.setdefault(r.origin, []).append(r)

    answers: dict[int, dict[str, _Result]] = {k: {} for k in turns}
    home: dict[int, list[int]] = {}  # turn -> input indexes of tool messages right after it
    for n, k in enumerate(turns):
        end = turns[n + 1] if n + 1 < len(turns) else len(kept)
        call_ids = {c.id for c in kept[k][1].tool_calls}
        home[k] = []
        adjacent = True
        for pos in range(k + 1, end):
            origin, m = kept[pos]
            if m.role is not Role.TOOL:
                adjacent = False
                continue
            if adjacent:
                home[k].append(origin)
            for r in by_message[origin]:
                cid = r.block.tool_call_id
                if cid in call_ids and cid not in answers[k] and not r.used:
                    r.used = True
                    answers[k][cid] = r
                    if not adjacent:
                        actions.append(RepairAction("relocated_result", origin, cid))
    # Results anywhere else that answer a still-unanswered call (misplaced before the call,
    # or after a later turn).
    for k in turns:
        for c in kept[k][1].tool_calls:
            if c.id in answers[k]:
                continue
            for r in results:
                if not r.used and r.block.tool_call_id == c.id:
                    r.used = True
                    answers[k][c.id] = r
                    actions.append(RepairAction("relocated_result", r.origin, c.id))
                    break
    all_call_ids = {c.id for k in turns for c in kept[k][1].tool_calls}
    home_messages = {origin for h in home.values() for origin in h}
    dropped_messages: set[int] = set()
    for origin, rs in by_message.items():
        if origin not in home_messages and not any(r.used for r in rs):
            dropped_messages.add(origin)
            actions.append(
                RepairAction(
                    "dropped_orphan_tool_message",
                    origin,
                    detail=f"results for {[r.block.tool_call_id for r in rs]}",
                )
            )
    for r in results:
        if not r.used and r.origin not in dropped_messages:
            kind = (
                "dropped_duplicate_result"
                if r.block.tool_call_id in all_call_ids
                else "dropped_orphan_result"
            )
            actions.append(RepairAction(kind, r.origin, r.block.tool_call_id))

    # 3. Rebuild.
    out: list[Message] = []
    pending_trailing = False
    for pos, (origin, msg) in enumerate(kept):
        if msg.role is Role.TOOL:
            continue
        out.append(msg)
        if pos not in answers:
            continue
        calls = msg.tool_calls
        found = answers[pos]
        is_last = all(m.role is Role.TOOL for _, m in kept[pos + 1 :])
        if not found and is_last and not close_trailing_calls:
            pending_trailing = True
            continue
        if len(home[pos]) > 1:
            actions.append(
                RepairAction("merged_tool_messages", home[pos][0], detail=f"messages {home[pos]}")
            )
        rebuilt: list[ToolResultBlock] = []
        for c in calls:
            if c.id in found:
                rebuilt.append(found[c.id].block)
            else:
                rebuilt.append(_synthesise(c, side_effects))
                detail = "truncated arguments" if c.invalid_arguments is not None else "missing"
                actions.append(RepairAction("synthesized_result", origin, c.id, detail))
        home_ids = [
            r.block.tool_call_id
            for h in home[pos]
            for r in by_message[h]
            if found.get(r.block.tool_call_id) is r
        ]
        in_order = [c.id for c in calls if c.id in home_ids]
        if home_ids and home_ids != in_order:
            actions.append(RepairAction("reordered_results", home[pos][0]))
        original = messages[home[pos][0]] if len(home[pos]) == 1 else None
        if original is not None and original.tool_results == rebuilt:
            out.append(original)  # untouched: keep the same object
        else:
            out.append(Message.tool(*rebuilt))

    # 4. Report what could not be fixed.
    check = out[:-1] if pending_trailing else out
    for problem in Request(messages=check).conversation_problems():
        actions.append(RepairAction("unrepaired", -1, detail=problem))
    return RepairResult(messages=out, actions=actions)
