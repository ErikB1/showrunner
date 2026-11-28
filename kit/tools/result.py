"""What a tool returns: ``ToolOutput(content, items)``, and the error a tool raises for the model.

* **content** is what the *model* sees: text and image blocks that become the
  :class:`~kit.llm.types.ToolResultBlock`'s content.
* **items** are structured results for the *application* (artifacts, records,
  scores). They are reported on the execution record and never enter the model
  context.

Only an explicit :class:`ToolOutput` carries items. Any other return value is
model-visible content, coerced deterministically by :func:`coerce_output`:

==========================================  ===========================================
returned value                              model-visible content
==========================================  ===========================================
``ToolOutput``                              its content (items kept separately)
``str``                                     one text block
``TextBlock`` / ``ImageBlock``              that block
list/tuple of blocks (and ``str``), with    those blocks (strings → text blocks)
at least one block
``None``                                    ``"(no output)"``
anything else: Pydantic model, dataclass,   compact key-sorted JSON text
dict, list, tuple, number, bool, date, ...
==========================================  ===========================================

A tuple is plain data like a list (``(3, 4)`` → ``[3,4]``), and a list of plain
strings is data too (``["a","b"]``). Empty text blocks are dropped (providers
reject them); content left empty becomes ``"(no output)"``. Anything that cannot
be serialised to JSON is a tool bug and is reported as an internal error by the
executor.

``ToolError`` is the tool's way to say "this failed, tell the model": its
message is returned to the model verbatim as an ``is_error`` result. Any other
exception is an *unexpected* error, which the executor sanitises (see
:mod:`kit.tools.executor`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from kit.llm.types import ImageBlock, TextBlock, dumps_json

__all__ = ["NO_OUTPUT_TEXT", "ToolError", "ToolOutput", "coerce_output"]

NO_OUTPUT_TEXT = "(no output)"

ResultBlock = TextBlock | ImageBlock


class ToolError(Exception):
    """Raised by a tool to return ``message`` to the model as an error result.

    Use it for expected failures the model can act on ("no such file", "quota for
    this style exhausted, pick another"). The message must be safe to show the model.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


@dataclass(frozen=True)
class ToolOutput:
    """A tool result: ``content`` for the model, ``items`` for the application."""

    content: tuple[ResultBlock, ...] = ()
    items: tuple[Any, ...] = field(default=())

    def __init__(
        self,
        content: str | ResultBlock | Sequence[str | ResultBlock] = (),
        items: Sequence[Any] = (),
    ) -> None:
        object.__setattr__(self, "content", tuple(_blocks(content)))
        object.__setattr__(self, "items", tuple(items))

    @classmethod
    def text(cls, text: str, *items: Any) -> ToolOutput:
        return cls(text, items)

    @property
    def blocks(self) -> list[ResultBlock]:
        """Content for the result block: empty text blocks dropped, and ``(no output)``
        standing in for empty content."""
        kept = [b for b in self.content if not (isinstance(b, TextBlock) and b.text == "")]
        return kept or [TextBlock(text=NO_OUTPUT_TEXT)]


def _blocks(content: str | ResultBlock | Sequence[str | ResultBlock]) -> list[ResultBlock]:
    if isinstance(content, str):
        return [TextBlock(text=content)]
    if isinstance(content, TextBlock | ImageBlock):
        return [content]
    out: list[ResultBlock] = []
    for c in content:
        if isinstance(c, str):
            out.append(TextBlock(text=c))
        elif isinstance(c, TextBlock | ImageBlock):
            out.append(c)
        else:
            raise TypeError(f"tool content must be str, TextBlock or ImageBlock, not {type(c)!r}")
    return out


def _is_block_list(value: Any) -> bool:
    return (
        isinstance(value, list | tuple)
        and len(value) > 0
        and all(isinstance(v, str | TextBlock | ImageBlock) for v in value)
        and any(isinstance(v, TextBlock | ImageBlock) for v in value)
    )


def coerce_output(value: Any) -> ToolOutput:
    """Normalise whatever a tool returned into a :class:`ToolOutput` (rules: module doc).

    Raises ``TypeError`` / ``ValueError`` for values that cannot be serialised.
    """
    if isinstance(value, ToolOutput):
        return value
    if value is None:
        return ToolOutput()
    if isinstance(value, str | TextBlock | ImageBlock):
        return ToolOutput(value)
    if _is_block_list(value):
        return ToolOutput(value)
    if isinstance(value, BaseModel):
        return ToolOutput(dumps_json(value.model_dump(mode="json")))
    return ToolOutput(dumps_json(to_jsonable_python(value)))
