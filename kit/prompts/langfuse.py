"""Langfuse prompt source (optional; no Langfuse SDK import).

NOT RUN AGAINST A REAL LANGFUSE. There are no Langfuse keys on the machine this was built
on; it is tested only with a fake client. The mapping below follows Langfuse's prompt
management documentation and the Python SDK's ``get_prompt`` / ``TextPromptClient``
(langfuse-python ``langfuse/model.py``) as read in November 2026.

How Langfuse versions prompts
-----------------------------
* Every save of a prompt creates a new integer **version**. **Labels** point at versions:
  ``production`` (served when neither a version nor a label is asked for; a 404 if no
  version has it), ``latest`` (maintained by Langfuse: the newest version), and any
  custom label (``staging``, ...). Asking for both a version and a label is a 400.
* A prompt is **text** (one string) or **chat** (a list of messages and placeholders).
  This source serves text prompts only (a system prompt); a chat prompt is a
  :class:`~kit.prompts.base.PromptError`.
* Variables are ``{{name}}`` (whitespace inside the braces allowed), plain substitution:
  no logic, no includes. The SDK's ``compile()`` leaves a variable that was not passed as
  ``{{name}}`` in the text; this source is strict instead: ``render()`` takes exactly the
  variables the text uses. Values are inserted as ``str(value)``, ``None`` as an empty
  string, as the SDK does.

Mapping
-------
``get(name, version=7)`` fetches Langfuse version 7; ``get(name, label="staging")`` the
version labelled ``staging``; ``get(name)`` lets Langfuse serve ``production``. The
template's ``version`` is the content hash of the text (like every source) and its
``revision`` is Langfuse's version number, which is what Langfuse's own trace linking uses
(``{"name": ..., "version": int(revision)}``).

The client
----------
:class:`LangfuseClient` is the one method this source calls. It is shaped like the
SDK's ``Langfuse.get_prompt`` (``langfuse.get_client()``), which should satisfy it as is;
errors from the client (not found, network) propagate unchanged. The SDK caches prompts
client-side (60 s by default); a pinned ``version`` is the way to get a fixed text.
"""

from __future__ import annotations

import re
from typing import Any, Literal, Protocol

from kit.prompts.base import PromptError, PromptTemplate, content_version

__all__ = ["LangfuseClient", "LangfusePrompt", "LangfusePromptSource"]

# The SDK's TemplateParser takes each "{{" to the next "}}" and strips the name inside.
_VARIABLE = re.compile(r"\{\{(.*?)\}\}", re.DOTALL)


class LangfusePrompt(Protocol):
    """What the source reads from a fetched prompt (the SDK's ``TextPromptClient``)."""

    @property
    def name(self) -> str: ...
    @property
    def version(self) -> int: ...
    @property
    def prompt(self) -> str | list[Any]: ...


class LangfuseClient(Protocol):
    """The subset of the Langfuse SDK client this source uses."""

    def get_prompt(
        self,
        name: str,
        *,
        version: int | None = None,
        label: str | None = None,
        type: Literal["chat", "text"] = "text",  # noqa: A002 (the SDK's parameter name)
    ) -> LangfusePrompt: ...


class LangfusePromptSource:
    """Text prompts managed in Langfuse (see the module docstring)."""

    source = "langfuse"

    def __init__(self, client: LangfuseClient) -> None:
        self.client = client

    def get(
        self, name: str, *, version: str | int | None = None, label: str | None = None
    ) -> PromptTemplate:
        if version is not None and label is not None:
            raise PromptError("Langfuse takes a version or a label, not both")
        number: int | None = None
        if version is not None:
            if isinstance(version, str) and not version.isdigit():
                raise PromptError(f"a Langfuse version is a number, got {version!r}")
            number = int(version)
        fetched = self.client.get_prompt(name, version=number, label=label, type="text")
        text = fetched.prompt
        if not isinstance(text, str):
            raise PromptError(f"Langfuse prompt {name!r} is a chat prompt; only text prompts")

        def render(variables: dict[str, Any]) -> str:
            def value(match: re.Match[str]) -> str:
                v = variables[match.group(1).strip()]
                return "" if v is None else str(v)

            return _VARIABLE.sub(value, text)

        return PromptTemplate(
            name=name,
            source=self.source,
            version=content_version({name: text}),
            variables=frozenset(m.strip() for m in _VARIABLE.findall(text)),
            description=None,
            renderer=render,
            revision=str(fetched.version),
        )
