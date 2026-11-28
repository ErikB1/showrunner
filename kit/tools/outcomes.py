"""Call outcomes and the canonical model-facing texts for calls that did not run normally.

One vocabulary for the executor, the agent loop, repair and evals:
:class:`ToolOutcome` is the outcome of one tool call, and the helpers below
produce the exact ``is_error`` texts the model sees for calls that were lost,
not executed or skipped, so no caller has to copy them.

=================  ============================================================
outcome            meaning
=================  ============================================================
``ok``             ran and returned
``tool_error``     ran and raised ``ToolError`` (expected failure)
``invalid_arguments``  not run: unparseable or invalid arguments
``unknown_tool``   not run: no such tool
``denied``         not run: approval denied or missing
``skipped``        not run: an earlier side-effecting call failed
                   (``stop_on_failure``)
``not_executed``   certainly not run, for another reason (no slot within the
                   timeout, a deadline / cancellation before it started, ...)
``timeout``        started and timed out (side effects may have happened)
``internal_error`` started and failed unexpectedly (side effects may have happened)
``lost``           its result was lost (process killed or cancelled while it
                   ran): it **may or may not** have executed
=================  ============================================================
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import StrEnum

from kit.llm.types import TextBlock, ToolCallBlock, ToolResultBlock
from kit.messages.repair import (
    NO_RESULT_READ_TEXT,
    NO_RESULT_SIDE_EFFECT_TEXT,
    NO_RESULT_TEXT,
    TRUNCATED_ARGS_TEXT,
)
from kit.tools.policy import SideEffect
from kit.tools.toolset import Toolset

__all__ = [
    "NOT_EXECUTED_TEXT",
    "SKIPPED_TEXT",
    "ToolOutcome",
    "error_result",
    "lost_text",
    "not_executed_text",
    "skipped_text",
    "stop_on_failure_blocker",
]


class ToolOutcome(StrEnum):
    """What happened to one tool call (see the module docstring)."""

    OK = "ok"
    TOOL_ERROR = "tool_error"
    INVALID_ARGUMENTS = "invalid_arguments"
    UNKNOWN_TOOL = "unknown_tool"
    DENIED = "denied"
    SKIPPED = "skipped"
    NOT_EXECUTED = "not_executed"
    TIMEOUT = "timeout"
    INTERNAL_ERROR = "internal_error"
    LOST = "lost"


NOT_EXECUTED_TEXT = "Not executed: {reason}. The call was not run."
SKIPPED_TEXT = (
    "Not executed because an earlier call ({name!r}, id {call_id!r}) failed or was not "
    "approved. Call it again if it is still needed."
)


def error_result(call: ToolCallBlock, text: str) -> ToolResultBlock:
    """The ``is_error`` result answering ``call`` with ``text``."""
    return ToolResultBlock(
        tool_call_id=call.id, name=call.name, content=[TextBlock(text=text)], is_error=True
    )


def lost_text(tool_name: str, side_effect: SideEffect | str | None) -> str:
    """Text for a call whose result was lost (outcome ``lost``): it may or may not have
    executed. Worded by side-effect class: a ``read`` tool is safe to call again; for
    others the model is told to check whether the effect happened; ``None`` (unknown,
    or to force the cautious wording) gives the generic text."""
    if side_effect is None:
        return NO_RESULT_TEXT.format(name=tool_name)
    effect = SideEffect(side_effect)
    if effect is SideEffect.READ:
        return NO_RESULT_READ_TEXT.format(name=tool_name)
    return NO_RESULT_SIDE_EFFECT_TEXT.format(name=tool_name, side_effect=effect.value)


def not_executed_text(call: ToolCallBlock, reason: str) -> str:
    """Text for a call that certainly did not run (outcome ``not_executed``). A call
    whose arguments were truncated / not JSON gets the specific truncation text."""
    if call.invalid_arguments is not None:
        return TRUNCATED_ARGS_TEXT.format(name=call.name)
    return NOT_EXECUTED_TEXT.format(reason=reason)


def skipped_text(blocker: ToolCallBlock) -> str:
    """Text for a call skipped under ``stop_on_failure`` because ``blocker`` failed."""
    return SKIPPED_TEXT.format(name=blocker.name, call_id=blocker.id)


def _side_effecting(call: ToolCallBlock, toolset: Toolset) -> bool:
    effect = toolset.side_effect_of(call.name)
    return effect is None or effect is not SideEffect.READ


def stop_on_failure_blocker(
    calls: Sequence[ToolCallBlock],
    index: int,
    outcomes: Mapping[str, ToolOutcome | str],
    toolset: Toolset,
) -> ToolCallBlock | None:
    """The call that blocks ``calls[index]`` under ``stop_on_failure``, or None.

    ``calls[index]`` is blocked iff it is side-effecting (a non-``read`` tool, or an
    unknown one) and some earlier call is side-effecting and has an outcome other
    than ``ok`` in ``outcomes`` (by call id; calls without an entry have not
    finished and do not block). Returns the first such earlier call.
    """
    if not _side_effecting(calls[index], toolset):
        return None
    for earlier in calls[:index]:
        outcome = outcomes.get(earlier.id)
        if outcome is not None and outcome != ToolOutcome.OK and _side_effecting(earlier, toolset):
            return earlier
    return None
