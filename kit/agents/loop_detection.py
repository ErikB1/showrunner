"""Repeated-call loop detection (pure functions over the run's call history).

The loop records, for every executed tool turn, one *observation* per call: the call key
(``ToolExecutor.call_key``: the tool's idempotency key, i.e. tool name + validated
canonical arguments, so
``{"q": "x"}`` and ``{"q": "x", "limit": 10}`` with ``limit`` defaulting to 10 are the
same call; a ``raw:`` hash for calls whose arguments did not validate), the tool name and
a hash of the result the model got back.

Before a new turn's calls run, :func:`detect` looks for two patterns:

``repeat``
    A call key present in each of the ``max_repeats - 1`` turns immediately before this
    one **and** in this one: the model keeps making the same call. With
    ``require_same_result`` (default) the streak only counts while that call kept
    returning the *same* result, so a status call whose answer changes is not a loop.
``cycle``
    The turns end in ``cycle_repeats`` repetitions of a block of ``p`` turns
    (``2 <= p <= max_cycle_period``), e.g. A-B-A-B: the calls of every turn in the last
    ``p * (cycle_repeats - 1)`` turns equal those ``p`` turns earlier (and, with
    ``require_same_result``, so did their results). Blocks made of one repeated turn are
    left to ``repeat``.

No false positive on legitimately repeated reads with *different* arguments: the key
includes the canonical arguments. Identical calls *within* one turn are not a loop (the
executor runs them once). **Intentionally repeated identical calls** (polling a job
status until it changes) are fine while the result changes; a poll that keeps returning
the same answer *is* reported, unless the tool is declared ``repeatable=True``
(``ToolPolicy.repeatable``, e.g. a polling tool) or listed in the agent's
``LoopDetection.ignore_tools`` (for tools you do not own, e.g. mounted from MCP): their
calls are then invisible to the detector.

What the loop does with a finding is configured by ``on_detect``: ``"nudge"`` (default)
answers the repeated turn's calls with an ``is_error`` tool result telling the model it
is looping (the calls are **not executed**), and stops with ``loop_detected`` if a loop
is detected again after ``max_nudges`` nudges; ``"stop"`` stops at once. Nudged turns
are not recorded as observations, so repeating the call right after a nudge is detected
again immediately.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from kit.llm.types import ToolResultBlock, dumps_json

__all__ = [
    "DEFAULT_NUDGE",
    "LoopDetection",
    "LoopFinding",
    "Observation",
    "detect",
    "result_hash",
]

DEFAULT_NUDGE = (
    "Loop detected: you have made this same call to {tool!r} {repeats} times in a row "
    "and it was not run again. Repeating it will not change the result. Use the results "
    "you already have, try a different approach, or give your final answer."
)

Observation = tuple[str, str, str | None]
"""``(call_key, tool_name, result_hash)``."""


@dataclass(frozen=True)
class LoopDetection:
    """Loop-detection settings (see the module docstring)."""

    enabled: bool = True
    max_repeats: int = 3
    """A call made in this many consecutive turns (same result each time) is a loop."""
    max_cycle_period: int = 3
    cycle_repeats: int = 2
    ignore_tools: frozenset[str] = field(default_factory=frozenset)
    """Extra tools whose calls are never considered (besides ``repeatable`` ones), for
    tools whose policy you cannot change."""
    require_same_result: bool = True
    on_detect: Literal["nudge", "stop"] = "nudge"
    max_nudges: int = 1
    nudge_text: str = DEFAULT_NUDGE
    """Formatted with ``tool`` and ``repeats``."""

    def __post_init__(self) -> None:
        if self.max_repeats < 2:
            raise ValueError("max_repeats must be >= 2")
        if self.cycle_repeats < 2:
            raise ValueError("cycle_repeats must be >= 2")
        if self.max_cycle_period < 1 or self.max_nudges < 0:
            raise ValueError("max_cycle_period must be >= 1 and max_nudges >= 0")
        object.__setattr__(self, "ignore_tools", frozenset(self.ignore_tools))


@dataclass(frozen=True)
class LoopFinding:
    kind: Literal["repeat", "cycle"]
    tools: tuple[str, ...]
    keys: tuple[str, ...]
    repeats: int
    period: int = 1

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "tools": list(self.tools),
            "repeats": self.repeats,
            "period": self.period,
        }


def result_hash(result: ToolResultBlock) -> str:
    """Hash of what the model saw (content + error flag; the call id excluded)."""
    data = result.model_dump(mode="json", include={"content", "is_error", "name"})
    return hashlib.sha256(dumps_json(data).encode("utf-8")).hexdigest()[:16]


def detect(
    history: Sequence[Sequence[Observation]],
    current: Sequence[tuple[str, str]],
    settings: LoopDetection,
    *,
    repeatable: Callable[[str], bool] | None = None,
) -> LoopFinding | None:
    """A loop formed by ``current`` (``(key, tool)`` per call) after ``history``.

    Calls to tools in ``settings.ignore_tools`` or for which ``repeatable(name)`` is true
    (``Toolset.is_repeatable``: the tool's ``ToolPolicy.repeatable`` flag) are invisible.
    """
    if not settings.enabled:
        return None
    names = {o[1] for turn in history for o in turn} | {t for _, t in current}
    ignore = settings.ignore_tools | {n for n in names if repeatable is not None and repeatable(n)}
    past = [[o for o in turn if o[1] not in ignore] for turn in history]
    now = [(k, t) for k, t in current if t not in ignore]
    if not now:
        return None
    return _repeat(past, now, settings) or _cycle(past, now, settings)


def _repeat(
    past: list[list[Observation]], now: list[tuple[str, str]], s: LoopDetection
) -> LoopFinding | None:
    for key, tool in dict.fromkeys(now):
        streak = 0
        seen: str | None = None
        for turn in reversed(past):
            results = [o[2] for o in turn if o[0] == key]
            if not results:
                break
            res = results[0]
            if s.require_same_result:
                if streak and res != seen:
                    break
                seen = res
            streak += 1
        if streak + 1 >= s.max_repeats:
            return LoopFinding(kind="repeat", tools=(tool,), keys=(key,), repeats=streak + 1)
    return None


def _cycle(
    past: list[list[Observation]], now: list[tuple[str, str]], s: LoopDetection
) -> LoopFinding | None:
    keys = [frozenset(o[0] for o in turn) for turn in past] + [frozenset(k for k, _ in now)]
    obs = [frozenset((o[0], o[2]) for o in turn) for turn in past]
    n = len(keys)
    for p in range(2, s.max_cycle_period + 1):
        span = p * s.cycle_repeats
        if n < span:
            break
        window = keys[n - span :]
        if any(not k for k in window) or len(set(window[:p])) == 1:
            continue
        ok = True
        for j in range(n - p * (s.cycle_repeats - 1), n):
            if keys[j] != keys[j - p]:
                ok = False
                break
            if s.require_same_result and j < n - 1 and obs[j] != obs[j - p]:
                ok = False
                break
        if ok:
            tools = tuple(dict.fromkeys(t for _, t in now))
            return LoopFinding(
                kind="cycle",
                tools=tools,
                keys=tuple(sorted(keys[-1])),
                repeats=s.cycle_repeats,
                period=p,
            )
    return None
