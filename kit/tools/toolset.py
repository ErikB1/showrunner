"""``Toolset``: an immutable, deterministically ordered set of tools.

* **Deterministic order**: tools are kept sorted by name, so :meth:`Toolset.specs`
  is identical across runs regardless of how the toolset was assembled
  (dict/set iteration, MCP server listing order). Together with a frozen system
  prompt this keeps the tools → system prefix cache-stable.
* **Validation**: names must be valid on every provider and unique; the
  structured-output tool name is reserved.
* **Narrow-only**: a ``Toolset`` is immutable. Its methods (:meth:`subset`,
  :meth:`without`, :meth:`filter`, :meth:`read_only`) return *smaller* toolsets
  and raise when asked for a tool the set does not have. A later stage handed a
  narrowed toolset (and an executor bound to it) therefore cannot reach tools
  outside it: the plan's plan-then-execute injection defence. Building a
  toolset from several sources is a separate, explicit step
  (``Toolset([...])`` / :meth:`Toolset.union`), done by the code that owns them.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Iterator

from kit.llm.types import STRUCTURED_OUTPUT_TOOL_NAME, ToolSpec, dumps_json
from kit.tools.policy import SideEffect
from kit.tools.schema import ToolDefinitionError, check_tool_name
from kit.tools.tool import Tool

__all__ = ["Toolset"]


class Toolset:
    """Immutable registry of tools, ordered by name. See the module docstring."""

    __slots__ = ("_by_name", "_tools")

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        by_name: dict[str, Tool] = {}
        for t in tools:
            if not isinstance(t, Tool):
                raise TypeError(f"Toolset accepts Tool objects (use @tool), got {type(t)!r}")
            check_tool_name(t.name)
            if t.name == STRUCTURED_OUTPUT_TOOL_NAME:
                raise ToolDefinitionError(f"tool name {t.name!r} is reserved")
            if t.name in by_name:
                raise ToolDefinitionError(f"duplicate tool name {t.name!r}")
            by_name[t.name] = t
        self._tools: tuple[Tool, ...] = tuple(by_name[n] for n in sorted(by_name))
        self._by_name: dict[str, Tool] = {t.name: t for t in self._tools}

    @classmethod
    def union(cls, *toolsets: Toolset | Iterable[Tool]) -> Toolset:
        """Combine tool sources into one set (duplicate names are an error)."""
        return cls(t for ts in toolsets for t in ts)

    # ------------------------------------------------------------------ read access

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._by_name

    def __repr__(self) -> str:
        return f"Toolset({list(self.names)})"

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(t.name for t in self._tools)

    def get(self, name: str) -> Tool | None:
        return self._by_name.get(name)

    def __getitem__(self, name: str) -> Tool:
        found = self.get(name)
        if found is None:
            raise KeyError(name)
        return found

    def side_effect_of(self, name: str) -> SideEffect | None:
        """The tool's side-effect class (None for an unknown name); a lookup for
        :func:`kit.messages.repair_tool_calls`."""
        found = self._by_name.get(name)
        return found.policy.side_effect if found is not None else None

    def is_repeatable(self, name: str) -> bool:
        """Whether identical calls to ``name`` on successive turns are legitimate
        (``ToolPolicy.repeatable``, e.g. polling); False for unknown names. For loop
        detection."""
        found = self._by_name.get(name)
        return found is not None and found.policy.repeatable

    def specs(self) -> list[ToolSpec]:
        """The model-facing definitions, in deterministic (name) order."""
        return [t.spec for t in self._tools]

    def fingerprint(self) -> str:
        """Hash of :meth:`specs`; changes iff what the model sees changes (cache key)."""
        payload = dumps_json([s.model_dump(mode="json") for s in self.specs()])
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    # ------------------------------------------------------------------ narrowing

    def subset(self, names: Iterable[str]) -> Toolset:
        """Only the named tools. Every name must be in this set (it cannot add tools)."""
        wanted = list(names)
        unknown = [n for n in wanted if n not in self]
        if unknown:
            raise KeyError(f"cannot add tools not in this toolset: {unknown}")
        return Toolset(t for t in self._tools if t.name in wanted)

    def without(self, names: Iterable[str]) -> Toolset:
        """All tools except the named ones (unknown names are an error, to catch typos)."""
        drop = list(names)
        unknown = [n for n in drop if n not in self]
        if unknown:
            raise KeyError(f"tools not in this toolset: {unknown}")
        return Toolset(t for t in self._tools if t.name not in drop)

    def filter(self, predicate: Callable[[Tool], bool]) -> Toolset:
        return Toolset(t for t in self._tools if predicate(t))

    def read_only(self) -> Toolset:
        """Only tools whose side-effect class is ``read``."""
        return self.filter(lambda t: t.policy.side_effect is SideEffect.READ)
