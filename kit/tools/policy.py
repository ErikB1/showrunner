"""Per-tool execution policy: side-effect class, approval, timeout, idempotency.

The policy is declared next to the tool (``@tool(side_effect="spend", ...)``) and
enforced by :class:`~kit.tools.executor.ToolExecutor`; the model never sees it.

Side-effect classes
-------------------
Ordered from harmless to dangerous. The class drives three defaults (each can be
overridden explicitly on the policy):

==============  ===============================================  ==========  ==========  ==========
class           meaning                                          concurrent  idempotent  approval
==============  ===============================================  ==========  ==========  ==========
``read``        No externally visible effect: lookups, search,   yes         yes         no
                reading files/artifacts, pure computation.
                Safe to run concurrently, repeat or retry.
``write``       Changes state the system owns and can overwrite  no          no          no
                or roll back: writing an artifact, a DB row, a
                draft. Costs nothing.
``spend``       Costs money or metered quota (paid image/video   no          no          no
                generation, paid APIs). Repeating it pays again.
``irreversible`` Effects outside our control that cannot be      no          no          **yes**
                undone: publishing, sending messages, deleting
                user data.
==============  ===============================================  ==========  ==========  ==========

"Approval before spend" in the plan is enforced at the *stage* level (an
approval gate before the media stages run) and per tool where a tool sets
``needs_approval=True``; only ``irreversible`` tools default to it.

Idempotency key
---------------
:func:`idempotency_key` hashes the tool name and the **validated, canonical**
arguments (:func:`kit.tools.tool.canonicalize`: defaults filled in, sets sorted,
key-sorted JSON, so identical in every process whatever ``PYTHONHASHSEED``), so
``{"q": "x"}`` and ``{"q": "x", "limit": 10}`` (``limit`` defaulting to 10) get the
same key. The executor computes it for every call whose arguments validate and
passes it to the tool (via :class:`~kit.tools.tool.ToolCallContext`) and to the
execution record, so a later job table can deduplicate retried or replayed
calls across processes. Within one batch, the executor itself runs identical
calls to an idempotent tool only once.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from kit.llm.types import dumps_json

__all__ = ["SideEffect", "ToolPolicy", "idempotency_key"]


class SideEffect(StrEnum):
    """What calling a tool does to the world (see the module docstring)."""

    READ = "read"
    WRITE = "write"
    SPEND = "spend"
    IRREVERSIBLE = "irreversible"


@dataclass(frozen=True)
class ToolPolicy:
    """How the executor runs one tool. ``None`` fields take the side-effect class default."""

    side_effect: SideEffect = SideEffect.READ
    needs_approval: bool | None = None
    """Ask the approver before running. Default: True only for ``irreversible``."""
    timeout_s: float | None = None
    """Per-call wall-clock limit. None = the executor's ``default_timeout_s``."""
    idempotent: bool | None = None
    """Same canonical args ⇒ same effect and result, so duplicates may be collapsed.
    Default: True only for ``read``."""
    concurrent: bool | None = None
    """May run concurrently with other concurrent calls of a batch. Default: True only for
    ``read``. Set it for e.g. independent ``spend`` calls (N image candidates)."""
    repeatable: bool = False
    """Identical calls on successive turns are legitimate (polling a job's status, a
    clock): loop detection should not treat them as a loop. Has no effect on
    in-batch deduplication (that is ``idempotent``)."""
    interrupts: bool = False
    """The tool may pause the run with LangGraph ``interrupt()`` (e.g. ``ask_user``).
    Such a tool never runs concurrently with anything (it is a barrier, like a write):
    LangGraph pairs resume values with ``interrupt()`` calls by the order they are
    reached, which concurrent tools would make nondeterministic. Calling ``interrupt()``
    from a tool without this flag is unsupported; the executor raises
    :class:`~kit.tools.executor.UndeclaredInterruptError` when it sees it happen
    alongside concurrent siblings.

    **The tool body re-runs from the top on every resume.** LangGraph resumes a
    paused node by running it again; ``interrupt()`` then returns the answer instead
    of pausing. So everything before the ``interrupt()`` call runs once per attempt:
    keep it free of side effects (do lookups there, do writes *after* ``interrupt()``
    returns), or make it idempotent. A tool that runs a nested batch (an agent-as-tool
    that may pause) re-runs that inner batch on resume, including its calls that
    already finished; a sub-agent with side effects that may pause should be its own
    graph with its own checkpointer, not a plain nested ``execute``.

    Answering the pause: resume with ``Command(resume=value)``, or, when several
    interrupts are pending (or to be explicit), by interrupt id:
    ``Command(resume={interrupt.id: value})``. Beware that a plain *empty dict*
    ``Command(resume={})`` is read by LangGraph as an (empty) id map, i.e. "no
    answer": the interrupt fires again. To send an empty value, address it by id."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "side_effect", SideEffect(self.side_effect))
        if self.timeout_s is not None and self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if self.interrupts and self.concurrent:
            raise ValueError("a tool that interrupts cannot be concurrent")

    @property
    def requires_approval(self) -> bool:
        if self.needs_approval is not None:
            return self.needs_approval
        return self.side_effect is SideEffect.IRREVERSIBLE

    @property
    def is_idempotent(self) -> bool:
        if self.idempotent is not None:
            return self.idempotent
        return self.side_effect is SideEffect.READ

    @property
    def is_concurrent(self) -> bool:
        if self.interrupts:
            return False
        if self.concurrent is not None:
            return self.concurrent
        return self.side_effect is SideEffect.READ


def idempotency_key(tool_name: str, canonical_args: dict[str, Any]) -> str:
    """Stable key for a call: sha256 of the tool name and canonical (validated) arguments."""
    payload = dumps_json({"args": canonical_args, "tool": tool_name})
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()
