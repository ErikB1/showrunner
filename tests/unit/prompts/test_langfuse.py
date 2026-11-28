"""Langfuse prompt source against a fake client (no Langfuse SDK, no network)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal

import pytest

from kit.prompts import (
    LangfusePromptSource,
    MemoryPromptSource,
    PromptError,
    PromptRenderError,
    PromptSource,
    prompt_source,
)


@dataclass
class FakePrompt:
    name: str
    version: int
    prompt: str | list[Any]


@dataclass
class FakeLangfuse:
    """Langfuse's behaviour: versions 1..n, labels point at versions, production by default."""

    versions: dict[str, list[str | list[Any]]]
    labels: dict[str, dict[str, int]]
    calls: list[dict[str, Any]] = field(default_factory=list)

    def get_prompt(
        self,
        name: str,
        *,
        version: int | None = None,
        label: str | None = None,
        type: Literal["chat", "text"] = "text",  # noqa: A002
    ) -> FakePrompt:
        self.calls.append({"name": name, "version": version, "label": label, "type": type})
        if version is None:
            version = self.labels[name][label or "production"]
        return FakePrompt(name=name, version=version, prompt=self.versions[name][version - 1])


@pytest.fixture
def client() -> FakeLangfuse:
    return FakeLangfuse(
        versions={
            "critic": [
                "As an {{criticlevel}} critic, do you like {{ movie }}?",
                "As a {{ criticlevel }} critic, rate {{movie}}. {{movie}}!",
                "As an {{criticlevel}} critic, do you like {{ movie }}?",  # v1's text again
            ],
            "chatty": [[{"type": "message", "role": "system", "content": "hi"}]],
        },
        labels={
            "critic": {"production": 1, "staging": 2, "latest": 3},
            "chatty": {"production": 1},
        },
    )


def test_default_fetch_is_production(client: FakeLangfuse) -> None:
    template = LangfusePromptSource(client).get("critic")
    assert client.calls == [{"name": "critic", "version": None, "label": None, "type": "text"}]
    assert template.revision == "1"
    assert template.variables == {"criticlevel", "movie"}
    rendered = template.render(criticlevel="expert", movie="Dune 2")
    assert rendered.text == "As an expert critic, do you like Dune 2?"
    assert (rendered.name, rendered.source, rendered.revision) == ("critic", "langfuse", "1")


def test_label_and_version_are_passed_through(client: FakeLangfuse) -> None:
    source = LangfusePromptSource(client)
    assert source.get("critic", label="staging").revision == "2"
    assert source.get("critic", version=2).revision == "2"
    assert source.get("critic", version="3").revision == "3"
    assert [c["version"] for c in client.calls] == [None, 2, 3]
    assert [c["label"] for c in client.calls] == ["staging", None, None]


def test_repeated_variable_and_whitespace(client: FakeLangfuse) -> None:
    rendered = (
        LangfusePromptSource(client)
        .get("critic", version=2)
        .render(criticlevel="harsh", movie="Heat")
    )
    assert rendered.text == "As a harsh critic, rate Heat. Heat!"


def test_version_is_a_content_hash(client: FakeLangfuse) -> None:
    source = LangfusePromptSource(client)
    v1, v2, v3 = (source.get("critic", version=n) for n in (1, 2, 3))
    assert v1.version != v2.version
    assert v1.version == v3.version  # same text, same version; the revision differs
    assert v1.revision != v3.revision


def test_strict_variables(client: FakeLangfuse) -> None:
    template = LangfusePromptSource(client).get("critic")
    with pytest.raises(PromptRenderError, match="missing"):
        template.render(criticlevel="expert")
    with pytest.raises(PromptRenderError, match="unexpected"):
        template.render(criticlevel="expert", movie="x", film="y")


def test_none_renders_empty_like_the_sdk(client: FakeLangfuse) -> None:
    rendered = LangfusePromptSource(client).get("critic").render(criticlevel=None, movie=3)
    assert rendered.text == "As an  critic, do you like 3?"


def test_no_template_logic(client: FakeLangfuse) -> None:
    client.versions["raw"] = ["{% if x %}{{ x }}{% endif %} {# kept #}"]
    client.labels["raw"] = {"production": 1}
    rendered = LangfusePromptSource(client).get("raw").render(x="X")
    assert rendered.text == "{% if x %}X{% endif %} {# kept #}"


def test_chat_prompts_are_refused(client: FakeLangfuse) -> None:
    with pytest.raises(PromptError, match="chat prompt"):
        LangfusePromptSource(client).get("chatty")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({"version": 1, "label": "staging"}, "not both"), ({"version": "v1"}, "a number")],
)
def test_bad_selectors(client: FakeLangfuse, kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(PromptError, match=match):
        LangfusePromptSource(client).get("critic", **kwargs)
    assert client.calls == []


def test_client_errors_propagate(client: FakeLangfuse) -> None:
    with pytest.raises(KeyError):
        LangfusePromptSource(client).get("missing")


def test_identity_is_json_serialisable(client: FakeLangfuse) -> None:
    rendered = LangfusePromptSource(client).get("critic").render(criticlevel="a", movie="b")
    dumped = rendered.model_dump(mode="json", exclude={"text"})
    assert json.loads(json.dumps(dumped)) == {
        "name": "critic",
        "source": "langfuse",
        "version": rendered.version,
        "revision": "1",
    }
    assert rendered.labels()["prompt_revision"] == "1"


def test_protocol_and_composition(client: FakeLangfuse, tmp_path: Any) -> None:
    source = prompt_source(tmp_path, langfuse=client)
    assert isinstance(source, LangfusePromptSource)
    assert isinstance(source, PromptSource)


def test_child_labels_override_a_parents_revision(client: FakeLangfuse) -> None:
    parent = LangfusePromptSource(client).get("critic").render(criticlevel="a", movie="b")
    child = MemoryPromptSource({"c": "child"}).get("c").render()
    merged = {**parent.labels(), **child.labels()}  # how RunInfo.create merges labels
    assert merged == child.labels()
    assert merged["prompt_revision"] == ""
