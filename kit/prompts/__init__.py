"""Prompts as versioned files: the :class:`PromptSource` protocol and its implementations.

* :class:`FilePromptSource`: Jinja templates in a repository directory (the default; layout
  in :mod:`kit.prompts.files`).
* :class:`MemoryPromptSource`: the same, from a dict (tests).
* :class:`LangfusePromptSource`: text prompts managed in Langfuse (optional, through a
  client you pass in; never run against a real Langfuse, see :mod:`kit.prompts.langfuse`).

Usage::

    prompts = prompt_source("studio/prompts")  # or prompt_source(..., langfuse=client)
    system = prompts.get("interview/system").render(brief=brief)
    app = Agent(name="interviewer", model=model, system=system.text).compile()
    await app.run(..., context=RunContext(labels=system.labels()))

A rendered prompt carries its identity (name, source, content-hash version, store
revision); see :mod:`kit.prompts.base`.
"""

from __future__ import annotations

from pathlib import Path

from kit.prompts.base import (
    PromptError,
    PromptNotFound,
    PromptRenderError,
    PromptSource,
    PromptTemplate,
    PromptVersionMismatch,
    RenderedPrompt,
    content_version,
)
from kit.prompts.files import FilePromptSource, JinjaPromptSource, MemoryPromptSource
from kit.prompts.langfuse import LangfuseClient, LangfusePrompt, LangfusePromptSource

__all__ = [
    "FilePromptSource",
    "JinjaPromptSource",
    "LangfuseClient",
    "LangfusePrompt",
    "LangfusePromptSource",
    "MemoryPromptSource",
    "PromptError",
    "PromptNotFound",
    "PromptRenderError",
    "PromptSource",
    "PromptTemplate",
    "PromptVersionMismatch",
    "RenderedPrompt",
    "content_version",
    "prompt_source",
]


def prompt_source(directory: str | Path, *, langfuse: LangfuseClient | None = None) -> PromptSource:
    """The repository's prompt files, unless a Langfuse client is configured."""
    if langfuse is not None:
        return LangfusePromptSource(langfuse)
    return FilePromptSource(directory)
