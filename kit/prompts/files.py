"""Jinja prompt sources: a directory of template files (the default) and an in-memory dict.

Layout
------
One file per prompt, ``<directory>/<name>.j2``, UTF-8. The prompt name is the path under
the directory without ``.j2``, with ``/`` separators: ``prompts/interview/system.j2`` is
``"interview/system"``. Includes, imports and ``extends`` use the same names, relative
to the directory root (``{% include "shared/style" %}``), and must each name one template
with a string literal: the version has to cover every file a prompt reads, so the set of
files must be known when it is loaded (variable names, list fallbacks and
``ignore missing`` are not supported). Nothing outside the directory can be read: ``..``,
absolute names and symlinks that resolve outside it are refused.

A file may start with YAML front-matter between two ``---`` lines::

    ---
    description: System prompt of the interview agent.
    variables: [brief, missing_fields]
    ---
    You are interviewing a client about {{ brief.title }}. ...

Both keys are optional; other keys are an error. When ``variables`` is declared,
``render()`` takes exactly those names (a missing or an unexpected one is an error); it is
not checked against the template. Without it, ``render()`` accepts any variables. Either
way a variable the template reads but was not given is an error (``StrictUndefined``), never
an empty string. Front-matter is removed before Jinja sees the file (in included files
too); only the requested prompt's own front-matter is read.

Rendering
---------
Jinja with ``StrictUndefined`` (an undefined variable or attribute raises), no
autoescaping, ``trim_blocks`` and ``lstrip_blocks`` (a line holding only a ``{% %}`` tag
leaves no blank line or indentation behind), ``\\n`` line endings, and the file's final
newline dropped. Jinja's ``random`` filter and ``lipsum`` global are removed (a render
depends only on the text and the variables). Files are read with universal newlines and a
UTF-8 byte-order mark is dropped, so a CRLF or BOM checkout renders and hashes like a plain
LF one.

Each :meth:`~JinjaPromptSource.get` reads the prompt's files once and the returned
template renders from that snapshot, so the text it renders is always the text its
``version`` hashes, even if the files change afterwards.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jinja2
import yaml
from jinja2 import nodes

from kit.prompts.base import (
    PromptError,
    PromptNotFound,
    PromptRenderError,
    PromptTemplate,
    PromptVersionMismatch,
    content_version,
)

__all__ = ["FilePromptSource", "JinjaPromptSource", "MemoryPromptSource"]

SUFFIX = ".j2"
_FRONT_MATTER_KEYS = {"description", "variables"}


class JinjaPromptSource:
    """Loads Jinja prompts from :meth:`read`; subclasses say where the text comes from."""

    source: str = "jinja"

    def read(self, name: str) -> str:
        """The raw text of template ``name``; :class:`PromptNotFound` if there is none."""
        raise NotImplementedError

    def get(
        self, name: str, *, version: str | int | None = None, label: str | None = None
    ) -> PromptTemplate:
        if label is not None:
            raise PromptError(f"{self.source} prompts have no labels (got label={label!r})")
        texts: dict[str, str] = {}  # template name -> raw text: what the version hashes
        bodies: dict[str, str] = {}  # template name -> text without front-matter
        env = _environment(bodies)
        front: dict[str, Any] = {}
        pending = [name]
        while pending:
            current = pending.pop()
            if current in texts:
                continue
            text = self.read(current)
            header, body = _split_front_matter(current, text)
            if current == name:
                front = header
            texts[current], bodies[current] = text, body
            try:
                tree = env.parse(body, name=current)
            except jinja2.TemplateSyntaxError as exc:
                raise PromptError(f"prompt {current!r}: {exc}") from exc
            for ref in tree.find_all(
                (nodes.Extends, nodes.Include, nodes.Import, nodes.FromImport)
            ):
                target = ref.template
                if not (isinstance(target, nodes.Const) and isinstance(target.value, str)) or (
                    isinstance(ref, nodes.Include) and ref.ignore_missing
                ):
                    raise PromptError(
                        f"prompt {current!r}: not supported: includes, imports and extends must "
                        "name one template with a string literal, without 'ignore missing'"
                    )
                pending.append(target.value)

        declared = front.get("variables")
        computed = content_version(texts)
        if version is not None and str(version) != computed:
            raise PromptVersionMismatch(
                f"prompt {name!r}: pinned version {version!r}, the {self.source} source has "
                f"{computed!r}"
            )
        try:
            template = env.get_template(name)
        except jinja2.TemplateError as exc:  # e.g. an unknown filter
            raise PromptError(f"prompt {name!r}: {exc}") from exc

        def render(variables: dict[str, Any]) -> str:
            try:
                return template.render(variables)
            except jinja2.TemplateError as exc:
                raise PromptRenderError(f"prompt {name!r}: {exc}") from exc

        return PromptTemplate(
            name=name,
            source=self.source,
            version=computed,
            variables=None if declared is None else frozenset(declared),
            description=front.get("description"),
            renderer=render,
        )


class FilePromptSource(JinjaPromptSource):
    """Prompts stored as ``<directory>/<name>.j2`` files (see the module docstring)."""

    source = "files"

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).resolve()
        if not self.directory.is_dir():
            raise PromptError(f"prompt directory {str(directory)!r} does not exist")

    def read(self, name: str) -> str:
        parts = name.split("/")
        if any(p in ("", ".", "..") or "\\" in p for p in parts):
            raise PromptNotFound(f"invalid prompt name {name!r}")
        path = self.directory.joinpath(*parts[:-1], parts[-1] + SUFFIX).resolve()
        if not path.is_relative_to(self.directory):
            raise PromptNotFound(f"prompt {name!r} resolves outside {self.directory}")
        if not path.is_file():
            raise PromptNotFound(f"no prompt {name!r} ({path} does not exist)")
        return path.read_text(encoding="utf-8-sig")


class MemoryPromptSource(JinjaPromptSource):
    """Prompts held in a dict of name → template text (for tests)."""

    source = "memory"

    def __init__(self, templates: Mapping[str, str]) -> None:
        self.templates = dict(templates)

    def read(self, name: str) -> str:
        try:
            return self.templates[name]
        except KeyError:
            raise PromptNotFound(f"no prompt {name!r} in memory source") from None


def _environment(bodies: dict[str, str]) -> jinja2.Environment:
    env = jinja2.Environment(
        loader=jinja2.DictLoader(bodies),
        undefined=jinja2.StrictUndefined,
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=False,
        newline_sequence="\n",
        auto_reload=False,
    )
    del env.filters["random"], env.globals["lipsum"]  # nondeterministic
    return env


def _split_front_matter(name: str, text: str) -> tuple[dict[str, Any], str]:
    lines = text.split("\n")
    if lines[0] != "---":
        return {}, text
    try:
        end = lines.index("---", 1)
    except ValueError:
        raise PromptError(f"prompt {name!r}: front-matter has no closing '---' line") from None
    try:
        header = yaml.safe_load("\n".join(lines[1:end])) or {}
    except yaml.YAMLError as exc:
        raise PromptError(f"prompt {name!r}: invalid front-matter: {exc}") from exc
    if not isinstance(header, dict):
        raise PromptError(f"prompt {name!r}: front-matter must be a mapping")
    unknown = set(header) - _FRONT_MATTER_KEYS
    if unknown:
        raise PromptError(f"prompt {name!r}: unknown front-matter keys {sorted(unknown)}")
    description = header.get("description")
    if description is not None and not isinstance(description, str):
        raise PromptError(f"prompt {name!r}: description must be a string")
    variables = header.get("variables")
    if variables is not None and not (
        isinstance(variables, list) and all(isinstance(v, str) for v in variables)
    ):
        raise PromptError(f"prompt {name!r}: variables must be a list of names")
    return header, "\n".join(lines[end + 1 :])
