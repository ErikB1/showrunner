"""The prompt interfaces: :class:`PromptSource`, :class:`PromptTemplate`, :class:`RenderedPrompt`.

A source returns a template by name; ``template.render(**variables)`` returns a
:class:`RenderedPrompt`: the text plus the identity of the template that produced it.

Identity
--------
``name``       the prompt name (``"interview/system"``)
``source``     where it came from: ``"files"``, ``"memory"`` or ``"langfuse"``
``version``    a content hash (:func:`content_version`) of every template text the prompt is
               rendered from, so it changes when, and only when, that text changes
``revision``   the store's own id for the revision, if it has one (a Langfuse version
               number); ``None`` for files

Put :meth:`RenderedPrompt.labels` into ``RunContext(labels=...)`` and the prompt's identity
reaches every ``Request.metadata`` (so the cost ledger) of the run; eval results and traces
record ``rendered.model_dump(mode="json", exclude={"text"})``.

Rendering is strict: when a template declares its variables, :meth:`PromptTemplate.render`
takes exactly those (a missing or an unexpected one is a :class:`PromptRenderError`), and a
variable the template reads but was not given is always an error, never an empty string.
The output depends only on the template text and the variables (no clock, no randomness).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

__all__ = [
    "PromptError",
    "PromptNotFound",
    "PromptRenderError",
    "PromptSource",
    "PromptTemplate",
    "PromptVersionMismatch",
    "RenderedPrompt",
    "content_version",
]


class PromptError(Exception):
    """A prompt cannot be loaded or rendered (invalid template, bad front-matter, ...)."""


class PromptNotFound(PromptError, LookupError):
    """No prompt with this name in the source."""


class PromptVersionMismatch(PromptError):
    """A pinned version is not the version the source has."""


class PromptRenderError(PromptError):
    """Rendering failed: missing or unexpected variables, or an error inside the template."""


def content_version(texts: Mapping[str, str]) -> str:
    """The version of a prompt: sha256 over its template texts, keyed by template name.

    ``texts`` is every template the prompt reads (the prompt itself and everything it
    includes, imports or extends). Order does not matter; the first 16 hex digits are kept.
    """
    payload = json.dumps(sorted(texts.items()), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class RenderedPrompt(BaseModel):
    """A rendered prompt and the identity of the template that produced it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    name: str
    source: str
    version: str
    revision: str | None = None

    def labels(self) -> dict[str, str]:
        """Run labels (``RunContext(labels=...)``) naming this prompt: they reach every
        request's metadata and so the cost ledger."""
        return {
            "prompt": self.name,
            "prompt_version": self.version,
            "prompt_source": self.source,
            # always set (a nested agent's labels must not inherit its parent's revision)
            "prompt_revision": self.revision or "",
        }


@dataclass(frozen=True)
class PromptTemplate:
    """A loaded prompt: identity, declared variables and a render function.

    Sources build these; callers use :meth:`render`. ``variables`` is the declared set of
    keyword arguments :meth:`render` requires, exactly; ``None`` when the template declares
    none, and then :meth:`render` accepts any (a value the template reads but was not given
    still raises when the template reaches it).
    """

    name: str
    source: str
    version: str
    variables: frozenset[str] | None
    description: str | None
    renderer: Callable[[dict[str, Any]], str] = field(repr=False, compare=False)
    """Turns the checked variables into text (set by the source)."""
    revision: str | None = None

    def render(self, **variables: Any) -> RenderedPrompt:
        given = set(variables)
        if self.variables is not None and given != self.variables:
            missing = sorted(self.variables - given)
            unexpected = sorted(given - self.variables)
            raise PromptRenderError(
                f"prompt {self.name!r}: missing variables {missing}, unexpected {unexpected}"
            )
        text = self.renderer(variables)
        return RenderedPrompt(
            text=text,
            name=self.name,
            source=self.source,
            version=self.version,
            revision=self.revision,
        )


@runtime_checkable
class PromptSource(Protocol):
    """Where prompts come from.

    ``version`` pins the revision to return, in the source's own terms: the content hash
    for files (a check: a directory holds one revision, so a different hash is a
    :class:`PromptVersionMismatch`), the version number for Langfuse. ``label`` selects a
    labelled revision in a store that has labels (Langfuse); a file source rejects it.
    A missing prompt raises :class:`PromptNotFound`.
    """

    def get(
        self, name: str, *, version: str | int | None = None, label: str | None = None
    ) -> PromptTemplate: ...
