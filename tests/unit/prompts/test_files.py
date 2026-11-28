"""Jinja prompt sources: files in a directory and an in-memory dict."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from kit.prompts import (
    FilePromptSource,
    MemoryPromptSource,
    PromptError,
    PromptNotFound,
    PromptRenderError,
    PromptSource,
    PromptVersionMismatch,
    RenderedPrompt,
    prompt_source,
)


def write(root: Path, name: str, text: str) -> Path:
    path = root / f"{name}.j2"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    d = tmp_path / "prompts"
    d.mkdir()
    write(
        d,
        "interview/system",
        "---\n"
        "description: Interview system prompt.\n"
        "variables: [topic, rules]\n"
        "---\n"
        "You interview the client about {{ topic }}.\n"
        "{% include 'shared/rules' %}\n",
    )
    write(
        d,
        "shared/rules",
        "Rules:\n{% for r in rules %}\n- {{ r }}\n{% endfor %}\n",
    )
    return d


VARS = {"topic": "a noir short", "rules": ["ask one question", "be brief"]}
EXPECTED = "You interview the client about a noir short.\nRules:\n- ask one question\n- be brief\n"


# ------------------------------------------------------------------- rendering


def test_renders_with_front_matter_removed_and_include(root: Path) -> None:
    template = FilePromptSource(root).get("interview/system")
    assert template.description == "Interview system prompt."
    assert template.variables == {"topic", "rules"}
    assert template.render(**VARS).text == EXPECTED


def test_render_is_byte_stable_across_loads_and_calls(root: Path) -> None:
    a = FilePromptSource(root).get("interview/system")
    b = FilePromptSource(root).get("interview/system")
    outputs = {a.render(**VARS).text.encode(), a.render(**VARS).text.encode()}
    outputs.add(b.render(**VARS).text.encode())
    assert len(outputs) == 1
    assert a.render(**VARS) == b.render(**VARS)


def test_crlf_files_render_and_hash_like_lf(root: Path, tmp_path: Path) -> None:
    other = tmp_path / "crlf"
    for name in ("interview/system", "shared/rules"):
        text = (root / f"{name}.j2").read_text(encoding="utf-8")
        dest = other / f"{name}.j2"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    lf = FilePromptSource(root).get("interview/system").render(**VARS)
    crlf = FilePromptSource(other).get("interview/system").render(**VARS)
    assert crlf.text == lf.text
    assert crlf.version == lf.version


def test_utf8_bom_is_dropped(root: Path, tmp_path: Path) -> None:
    other = tmp_path / "bom"
    for name in ("interview/system", "shared/rules"):
        text = (root / f"{name}.j2").read_text(encoding="utf-8")
        dest = other / f"{name}.j2"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))
    template = FilePromptSource(other).get("interview/system")
    assert template.description == "Interview system prompt."
    rendered = template.render(**VARS)
    assert rendered.text == EXPECTED
    assert rendered.version == FilePromptSource(root).get("interview/system").version


def test_block_tags_leave_no_blank_lines() -> None:
    source = MemoryPromptSource({"p": "A\n  {% if flag %}\n  B\n  {% endif %}\nC\n"})
    assert source.get("p").render(flag=True).text == "A\n  B\nC"
    assert source.get("p").render(flag=False).text == "A\nC"


def test_template_sees_the_snapshot_it_was_loaded_from(root: Path) -> None:
    template = FilePromptSource(root).get("interview/system")
    write(root, "shared/rules", "CHANGED {{ rules }}\n")
    assert template.render(**VARS).text == EXPECTED


def test_memory_source_matches_file_source(root: Path) -> None:
    texts = {
        name: (root / f"{name}.j2").read_text(encoding="utf-8")
        for name in ("interview/system", "shared/rules")
    }
    mem = MemoryPromptSource(texts).get("interview/system").render(**VARS)
    files = FilePromptSource(root).get("interview/system").render(**VARS)
    assert mem.text == files.text
    assert mem.version == files.version
    assert (mem.source, files.source) == ("memory", "files")


# ------------------------------------------------------------ strict variables


def test_undeclared_missing_variable_is_an_error_not_empty() -> None:
    template = MemoryPromptSource({"p": "Hello {{ who }}"}).get("p")
    assert template.variables is None
    with pytest.raises(PromptRenderError, match="'who' is undefined"):
        template.render()


def test_undeclared_template_accepts_any_variables() -> None:
    template = MemoryPromptSource({"p": "Hello {{ who }}"}).get("p")
    assert template.render(who="x", whom="y").text == "Hello x"


def test_declared_variable_not_passed_is_an_error() -> None:
    template = MemoryPromptSource({"p": "---\nvariables: [who, tone]\n---\nHello {{ who }}"}).get(
        "p"
    )
    assert template.variables == {"who", "tone"}
    with pytest.raises(PromptRenderError, match=r"missing variables \['tone'\]"):
        template.render(who="x")


def test_undeclared_variable_passed_to_a_declaring_template_is_an_error() -> None:
    template = MemoryPromptSource({"p": "---\nvariables: [who]\n---\nHello {{ who }}"}).get("p")
    with pytest.raises(PromptRenderError, match=r"unexpected \['whom'\]"):
        template.render(who="x", whom="y")


def test_declaration_is_not_checked_against_the_template() -> None:
    # a declared name the template does not read is fine; one it reads but nobody passes
    # still fails when rendering reaches it (StrictUndefined)
    template = MemoryPromptSource({"p": "---\nvariables: [topic]\n---\n{{ topci }}"}).get("p")
    with pytest.raises(PromptRenderError, match="'topci' is undefined"):
        template.render(topic="x")


def test_undefined_attribute_is_an_error() -> None:
    template = MemoryPromptSource({"p": "Hello {{ who.name }}"}).get("p")
    with pytest.raises(PromptRenderError, match="name"):
        template.render(who={})


# Composition where an included / base / imported template reads a name bound by the
# template that uses it. Each renders, with and without declared variables.
COMPOSED = {
    "include in a loop": (
        {"p": "{% for r in rules %}{% include 'item' %}; {% endfor %}", "item": "- {{ r }}"},
        "p",
        {"rules": ["x", "y"]},
        "- x; - y; ",
    ),
    "set before include": (
        {"p": "{% set who = name ~ '!' %}{% include 'part' %}", "part": "Hi {{ who }}"},
        "p",
        {"name": "Ann"},
        "Hi Ann!",
    ),
    "with before include": (
        {"p": "{% with who = name %}{% include 'part' %}{% endwith %}", "part": "Hi {{ who }}"},
        "p",
        {"name": "Ann"},
        "Hi Ann",
    ),
    "child sets what its base prints": (
        {
            "base": "{{ greeting }}, {% block body %}{% endblock %}",
            "child": "{% extends 'base' %}{% set greeting = 'Hello' %}"
            "{% block body %}{{ who }}{% endblock %}",
        },
        "child",
        {"who": "Ann"},
        "Hello, Ann",
    ),
    "imported macro reads a context name": (
        {
            "p": "{% from 'm' import f with context %}{{ f() }}",
            "m": "{% set sep = ': ' %}{% macro f() %}tone{{ sep }}{{ tone }}{% endmacro %}",
        },
        "p",
        {"tone": "calm"},
        "tone: calm",
    ),
}


@pytest.mark.parametrize("declared", [False, True])
@pytest.mark.parametrize("case", list(COMPOSED))
def test_composed_templates_render(case: str, declared: bool) -> None:
    templates, name, variables, expected = COMPOSED[case]
    templates = dict(templates)
    if declared:
        templates[name] = f"---\nvariables: {sorted(variables)}\n---\n{templates[name]}"
    template = MemoryPromptSource(templates).get(name)
    assert template.variables == (set(variables) if declared else None)
    assert template.render(**variables).text == expected


def test_import_without_context_cannot_see_inputs() -> None:
    # Jinja semantics: a macro imported without context never sees the render variables;
    # the error is loud, never an empty string
    source = MemoryPromptSource(
        {"p": "{% from 'm' import f %}{{ f() }}", "m": "{% macro f() %}{{ tone }}{% endmacro %}"}
    )
    with pytest.raises(PromptRenderError, match="'tone' is undefined"):
        source.get("p").render(tone="calm")


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("---\nvariables: [a]\n{{ a }}", "no closing"),
        ("---\nvars: [a]\n---\n{{ a }}", "unknown front-matter keys"),
        ("---\n- a\n---\n{{ a }}", "must be a mapping"),
        ("---\nvariables: a\n---\n{{ a }}", "list of names"),
        ("---\ndescription: [x]\n---\nx", "description must be a string"),
        ("---\nvariables: [a\n---\n{{ a }}", "invalid front-matter"),
        ("{% if %}", "prompt 'p'"),
        ("{% include name %}", "not supported"),
        ("{% include 'b' ignore missing %}", "not supported"),
        ("{% include ['missing', 'b'] %}", "not supported"),
        ("{% extends name %}", "not supported"),
        ("{% import name as m %}", "not supported"),
        ("{{ [1, 2, 3] | random }}", "random"),
    ],
)
def test_invalid_templates_fail_at_load(text: str, match: str) -> None:
    with pytest.raises(PromptError, match=match):
        MemoryPromptSource({"p": text, "b": "B"}).get("p")


def test_no_nondeterministic_globals() -> None:
    with pytest.raises(PromptRenderError, match="lipsum"):
        MemoryPromptSource({"p": "{{ lipsum() }}"}).get("p").render()


def test_extends_and_import_work_within_the_source() -> None:
    source = MemoryPromptSource(
        {
            "base": "Header\n{% block body %}{% endblock %}\n\nFooter",  # trim_blocks eats one
            "macros": "{% macro bullet(x) %}* {{ x }}{% endmacro %}",
            "child": (
                "{% extends 'base' %}{% from 'macros' import bullet %}"
                "{% block body %}{{ bullet(item) }}{% endblock %}"
            ),
        }
    )
    assert source.get("child").render(item="one").text == "Header\n* one\nFooter"


# --------------------------------------------------------------------- versions


def test_version_is_stable_for_unchanged_text(root: Path) -> None:
    a = FilePromptSource(root).get("interview/system").version
    b = FilePromptSource(root).get("interview/system").version
    assert a == b
    assert len(a) == 16


def test_version_changes_when_the_prompt_text_changes(root: Path) -> None:
    before = FilePromptSource(root).get("interview/system").version
    path = root / "interview/system.j2"
    path.write_text(path.read_text() + "Be kind.\n")
    assert FilePromptSource(root).get("interview/system").version != before


def test_version_changes_when_an_included_file_changes(root: Path) -> None:
    before = FilePromptSource(root).get("interview/system").version
    write(root, "shared/rules", "Rules (strict):\n{% for r in rules %}\n- {{ r }}\n{% endfor %}\n")
    assert FilePromptSource(root).get("interview/system").version != before


def test_version_changes_when_front_matter_changes(root: Path) -> None:
    before = FilePromptSource(root).get("interview/system").version
    path = root / "interview/system.j2"
    path.write_text(path.read_text().replace("Interview system", "The interview system"))
    assert FilePromptSource(root).get("interview/system").version != before


def test_version_ignores_unrelated_files(root: Path) -> None:
    before = FilePromptSource(root).get("interview/system").version
    write(root, "other", "unrelated {{ x }}\n")
    write(root, "shared/unused", "not included\n")
    assert FilePromptSource(root).get("interview/system").version == before


def test_version_ignores_variables_and_file_mtime(root: Path) -> None:
    before = FilePromptSource(root).get("interview/system")
    os.utime(root / "shared/rules.j2", (0, 0))
    after = FilePromptSource(root).get("interview/system")
    assert after.version == before.version
    other = after.render(topic="x", rules=[])
    assert other.version == before.render(**VARS).version


def test_pinned_version_matches_or_fails(root: Path) -> None:
    source = FilePromptSource(root)
    version = source.get("interview/system").version
    assert source.get("interview/system", version=version).version == version
    with pytest.raises(PromptVersionMismatch):
        source.get("interview/system", version="0000000000000000")


def test_file_source_has_no_labels(root: Path) -> None:
    with pytest.raises(PromptError, match="no labels"):
        FilePromptSource(root).get("interview/system", label="production")


# ------------------------------------------------------- missing and outside


def test_missing_prompt(root: Path) -> None:
    with pytest.raises(PromptNotFound, match="no prompt 'nope'"):
        FilePromptSource(root).get("nope")
    with pytest.raises(PromptNotFound):
        MemoryPromptSource({}).get("nope")


def test_missing_include(root: Path) -> None:
    write(root, "broken", "{% include 'shared/missing' %}")
    with pytest.raises(PromptNotFound, match="shared/missing"):
        FilePromptSource(root).get("broken")


def test_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(PromptError, match="does not exist"):
        FilePromptSource(tmp_path / "nope")


@pytest.mark.parametrize(
    "name", ["../secret", "shared/../../secret", "/etc/passwd", "", "a//b", "./x", "a\\..\\b"]
)
def test_names_outside_the_directory_are_refused(root: Path, name: str) -> None:
    (root.parent / "secret.j2").write_text("TOP SECRET")
    with pytest.raises(PromptNotFound):
        FilePromptSource(root).get(name)


def test_include_outside_the_directory_is_refused(root: Path) -> None:
    (root.parent / "secret.j2").write_text("TOP SECRET")
    write(root, "sneaky", "{% include '../secret' %}")
    with pytest.raises(PromptNotFound):
        FilePromptSource(root).get("sneaky")


def test_symlink_out_of_the_directory_is_refused(root: Path) -> None:
    secret = root.parent / "secret.j2"
    secret.write_text("TOP SECRET")
    (root / "link.j2").symlink_to(secret)
    with pytest.raises(PromptNotFound, match="outside"):
        FilePromptSource(root).get("link")


def test_symlink_inside_the_directory_is_allowed(root: Path) -> None:
    (root / "alias.j2").symlink_to(root / "shared" / "rules.j2")
    assert FilePromptSource(root).get("alias").render(rules=["x"]).text == "Rules:\n- x\n"


# ---------------------------------------------------------------- identity


def test_identity_is_on_the_rendered_prompt_and_json_serialisable(root: Path) -> None:
    rendered = FilePromptSource(root).get("interview/system").render(**VARS)
    dumped = rendered.model_dump(mode="json", exclude={"text"})
    assert dumped == {
        "name": "interview/system",
        "source": "files",
        "version": rendered.version,
        "revision": None,
    }
    assert json.loads(json.dumps(dumped)) == dumped
    assert RenderedPrompt.model_validate_json(rendered.model_dump_json()) == rendered
    assert rendered.labels() == {
        "prompt": "interview/system",
        "prompt_version": rendered.version,
        "prompt_source": "files",
        "prompt_revision": "",
    }


def test_sources_satisfy_the_protocol(root: Path) -> None:
    assert isinstance(FilePromptSource(root), PromptSource)
    assert isinstance(MemoryPromptSource({}), PromptSource)


def test_prompt_source_defaults_to_files(root: Path) -> None:
    assert isinstance(prompt_source(root), FilePromptSource)
