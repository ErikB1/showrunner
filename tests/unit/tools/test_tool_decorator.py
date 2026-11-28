"""@tool: names, descriptions, JSON Schema generation, rejected signatures, injection."""

from __future__ import annotations

import ast
import dataclasses
import os
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, date, datetime
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, TypedDict
from uuid import UUID, uuid4

import jsonschema
import pytest
from pydantic import BaseModel, ConfigDict, Field, Strict, field_validator
from pydantic import Field as PydField

from kit.llm.types import STRUCTURED_OUTPUT_TOOL_NAME, ToolCallBlock
from kit.tools import (
    Deps,
    Inject,
    MissingDependency,
    SideEffect,
    Tool,
    ToolArgumentError,
    ToolCallContext,
    ToolDefinitionError,
    ToolExecutor,
    ToolOutcome,
    ToolOutput,
    ToolPolicy,
    Toolset,
    canonicalize,
    parse_docstring,
    tool,
)


class Mood(Enum):
    CALM = "calm"
    TENSE = "tense"


class Shot(BaseModel):
    """One shot of the storyboard."""

    title: str
    seconds: float = 3.0
    mood: Mood = Mood.CALM


class Scene(BaseModel):
    name: str
    shots: list[Shot]


class Point(TypedDict):
    x: int
    y: int


class Node(BaseModel):
    label: str
    children: list[Node] = []


class Store:
    def __init__(self, name: str = "store") -> None:
        self.name = name


class SubStore(Store):
    pass


# ----------------------------------------------------------------------- basics


async def test_simple_tool_spec_and_invoke() -> None:
    @tool
    async def get_weather(city: str, days: int = 1) -> str:
        """Weather forecast for a city.

        Args:
            city: City name, e.g. "Paris".
            days: How many days ahead.
        """
        return f"{city}:{days}"

    assert isinstance(get_weather, Tool)
    assert get_weather.name == "get_weather"
    assert get_weather.spec.description == "Weather forecast for a city."
    assert get_weather.spec.parameters == {
        "type": "object",
        "properties": {
            "city": {"type": "string", "description": 'City name, e.g. "Paris".'},
            "days": {"type": "integer", "default": 1, "description": "How many days ahead."},
        },
        "required": ["city"],
        "additionalProperties": False,
    }
    out = await get_weather.invoke({"city": "Paris"})
    assert out == ToolOutput("Paris:1")


def test_name_and_description_overrides() -> None:
    @tool(name="lookup-v2", description="Explicit description.")
    async def whatever(q: str) -> str:
        """Docstring that is ignored."""
        return q

    assert whatever.spec.name == "lookup-v2"
    assert whatever.spec.description == "Explicit description."


def test_no_parameters_gives_empty_closed_object() -> None:
    @tool
    async def ping() -> str:
        return "pong"

    assert ping.spec.parameters == {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }
    assert ping.spec.description == ""


def test_field_description_wins_over_docstring_and_constraints_kept() -> None:
    @tool
    async def count(
        n: Annotated[int, Field(description="From Field.", ge=0, le=10)] = 1,
        m: int = 2,
    ) -> str:
        """Count.

        Args:
            n: From docstring (ignored).
            m: From docstring.
        """
        return str(n + m)

    props = count.spec.parameters["properties"]
    assert props["n"] == {
        "type": "integer",
        "default": 1,
        "description": "From Field.",
        "minimum": 0,
        "maximum": 10,
    }
    assert props["m"]["description"] == "From docstring."


def test_literals_enums_optionals_nested_models_inlined() -> None:
    @tool
    async def plan(
        scene: Scene,
        style: Literal["noir", "pastel"],
        mood: Mood = Mood.TENSE,
        note: str | None = None,
        tags: list[str] | None = None,
        at: Point | None = None,
    ) -> str:
        """Plan a scene."""
        return "ok"

    params = plan.spec.parameters
    assert "$defs" not in params
    assert "$ref" not in str(params)
    assert "'title': '" not in str(params)  # no schema titles (a *property* may be named title)
    assert params["required"] == ["scene", "style"]
    assert params["additionalProperties"] is False
    props = params["properties"]
    assert props["style"] == {"type": "string", "enum": ["noir", "pastel"]}
    assert props["mood"] == {"type": "string", "enum": ["calm", "tense"], "default": "tense"}
    assert props["note"] == {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}
    assert props["tags"] == {
        "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}],
        "default": None,
    }
    scene = props["scene"]
    assert scene["type"] == "object"
    assert scene["additionalProperties"] is False
    assert scene["required"] == ["name", "shots"]
    shot = scene["properties"]["shots"]["items"]
    assert shot == {
        "type": "object",
        "description": "One shot of the storyboard.",
        "properties": {
            "title": {"type": "string"},
            "seconds": {"type": "number", "default": 3.0},
            "mood": {"type": "string", "enum": ["calm", "tense"], "default": "calm"},
        },
        "required": ["title"],
        "additionalProperties": False,
    }
    point = props["at"]["anyOf"][0]
    assert point["additionalProperties"] is False
    assert point["required"] == ["x", "y"]


def test_map_types_keep_their_value_schema() -> None:
    @tool
    async def weights(w: dict[str, float]) -> str:
        return "ok"

    assert weights.spec.parameters["properties"]["w"] == {
        "type": "object",
        "additionalProperties": {"type": "number"},
    }


def test_data_valued_keys_are_not_rewritten() -> None:
    @tool
    async def f(opts: dict[str, Any] = {"title": "keep me"}) -> str:  # noqa: B006
        return "ok"

    assert f.spec.parameters["properties"]["opts"]["default"] == {"title": "keep me"}


def test_param_named_like_a_basemodel_attribute() -> None:
    @tool
    async def f(json: str, schema: int = 0, model_config: str = "") -> str:
        return f"{json}{schema}{model_config}"

    assert list(f.spec.parameters["properties"]) == ["json", "schema", "model_config"]


async def test_param_named_like_a_basemodel_attribute_invokes() -> None:
    @tool
    async def f(json: str, copy: int = 0) -> str:
        return f"{json}{copy}"

    assert (await f.invoke({"json": "a", "copy": 2})).content[0].text == "a2"  # type: ignore[union-attr]


def test_locally_defined_types_resolve() -> None:
    class Local(BaseModel):
        v: int

    @tool
    async def f(x: Local) -> str:
        return str(x.v)

    assert f.spec.parameters["properties"]["x"]["required"] == ["v"]


def test_strict_option_was_removed() -> None:
    async def f(a: str) -> str:
        return a

    with pytest.raises(TypeError):
        tool(strict=True)(f)  # type: ignore[call-overload]


# ----------------------------------------------------------------------- docstrings


def test_parse_docstring_google_multiline_and_other_sections() -> None:
    doc = """Summary line.

    More detail.

    Args:
        a (int): First
            continued here.
        b: Second.

    Returns:
        Something.
    """
    desc, params = parse_docstring(doc)
    assert desc == "Summary line.\n\nMore detail."
    assert params == {"a": "First continued here.", "b": "Second."}


def test_parse_docstring_keeps_unknown_sections() -> None:
    doc = """Search the corpus.

    Important:
        Never use this for user secrets.

    Args:
        q: Query.

    Raises:
        KeyError: never.

    Note:
        Results are cached.
    """
    desc, params = parse_docstring(doc)
    assert desc == (
        "Search the corpus.\n\nImportant:\n    Never use this for user secrets.\n\n"
        "Note:\n    Results are cached."
    )
    assert params == {"q": "Query."}


def test_parse_docstring_sphinx() -> None:
    desc, params = parse_docstring(
        "Do it.\n\n:param a: Alpha.\n:param int b: Beta\n    more.\n:returns: x\n"
    )
    assert desc == "Do it."
    assert params == {"a": "Alpha.", "b": "Beta more."}


# ----------------------------------------------------------------------- rejected signatures


def test_rejects_sync_function() -> None:
    with pytest.raises(ToolDefinitionError, match="async def"):

        @tool  # type: ignore[arg-type]
        def f(x: int) -> str:
            return ""


def test_rejects_var_args() -> None:
    with pytest.raises(ToolDefinitionError, match=r"\*args"):

        @tool
        async def f(*xs: int) -> str:
            return ""

    with pytest.raises(ToolDefinitionError, match=r"\*\*kwargs"):

        @tool
        async def g(**kw: int) -> str:
            return ""


def test_rejects_untyped_and_positional_only() -> None:
    with pytest.raises(ToolDefinitionError, match=r"'x'.*type annotation"):

        @tool
        async def f(x) -> str:
            return ""

    with pytest.raises(ToolDefinitionError, match="positional-only"):

        @tool
        async def g(x: int, /) -> str:
            return ""


@pytest.mark.parametrize(
    "name", ["1abc", "has space", "a" * 65, "dots.not.everywhere", "colon:x", "é"]
)
def test_rejects_names_not_valid_on_every_provider(name: str) -> None:
    async def f() -> str:
        return ""

    with pytest.raises(ToolDefinitionError, match="not valid on every provider"):
        tool(name=name)(f)


@pytest.mark.parametrize("name", ["_private", "a" * 64, "get-weather", "A_1"])
def test_accepts_valid_names(name: str) -> None:
    async def f() -> str:
        return ""

    assert tool(name=name)(f).name == name


def test_rejects_reserved_name_and_bad_param_names() -> None:
    async def f() -> str:
        return ""

    with pytest.raises(ToolDefinitionError, match="reserved"):
        tool(name=STRUCTURED_OUTPUT_TOOL_NAME)(f)

    with pytest.raises(ToolDefinitionError, match="parameter name"):

        @tool
        async def g(café: int) -> str:
            return ""


def test_rejects_unschemable_and_recursive_types() -> None:
    with pytest.raises(ToolDefinitionError, match="cannot build an argument schema"):

        @tool
        async def f(s: Store) -> str:
            return ""

    with pytest.raises(ToolDefinitionError, match="recursive"):

        @tool
        async def g(n: Node) -> str:
            return ""


def test_policy_keywords_and_policy_object_are_exclusive() -> None:
    async def f() -> str:
        return ""

    t = tool(side_effect="spend", timeout_s=5)(f)
    assert t.policy == ToolPolicy(side_effect=SideEffect.SPEND, timeout_s=5)
    with pytest.raises(ToolDefinitionError, match="either policy"):
        tool(policy=ToolPolicy(), side_effect="write")(f)


def test_policy_defaults_by_side_effect() -> None:
    read = ToolPolicy()
    assert (read.is_concurrent, read.is_idempotent, read.requires_approval) == (True, True, False)
    write = ToolPolicy(side_effect=SideEffect.WRITE)
    assert (write.is_concurrent, write.is_idempotent, write.requires_approval) == (
        False,
        False,
        False,
    )
    irr = ToolPolicy(side_effect=SideEffect.IRREVERSIBLE)
    assert irr.requires_approval
    assert not ToolPolicy(
        side_effect=SideEffect.IRREVERSIBLE, needs_approval=False
    ).requires_approval
    assert ToolPolicy(side_effect=SideEffect.SPEND, concurrent=True).is_concurrent
    with pytest.raises(ValueError, match="positive"):
        ToolPolicy(timeout_s=0)


# ----------------------------------------------------------------------- validation & invoke


async def test_invoke_validates_and_passes_nested_models() -> None:
    seen: list[Any] = []

    @tool
    async def plan(scene: Scene, n: int = 1) -> str:
        seen.append(scene)
        return "ok"

    await plan.invoke({"scene": {"name": "s", "shots": [{"title": "t"}]}, "n": 2})
    assert isinstance(seen[0], Scene)
    assert seen[0].shots[0].mood is Mood.CALM
    with pytest.raises(ToolArgumentError) as info:
        await plan.invoke({"scene": {"name": "s", "shots": []}, "extra": 1, "n": "2"})
    assert info.value.problems == [
        "extra: unexpected argument (not in the tool's schema)",
        "n: '2' is not of type 'integer'",
    ]
    assert len(seen) == 1


def test_canonical_args_and_idempotency_key_fill_defaults() -> None:
    @tool
    async def search(query: str, limit: int = 10) -> str:
        return ""

    a = search.validate({"query": "x"})
    b = search.validate({"limit": 10, "query": "x"})
    c = search.validate({"query": "x", "limit": 11})
    assert search.canonical_args(a) == {"query": "x", "limit": 10}
    assert search.idempotency_key(a) == search.idempotency_key(b)
    assert search.idempotency_key(a) != search.idempotency_key(c)
    assert search.idempotency_key(a).startswith("sha256:")


# ----------------------------------------------------------------------- dependency injection


async def test_injected_params_absent_from_schema_and_resolved_by_type_and_key() -> None:
    @tool
    async def save(
        text: str,
        store: Annotated[Store, Inject()],
        other: Annotated[Any, Inject("backup")],
        ctx: ToolCallContext,
    ) -> str:
        return f"{text}>{store.name}+{other.name}@{ctx.tool_name}"

    assert list(save.spec.parameters["properties"]) == ["text"]
    assert save.spec.parameters["required"] == ["text"]
    assert save.injected_params == ("store", "other", "ctx")
    out = await save.invoke({"text": "hi"}, deps=Deps(Store("main"), backup=Store("bk")))
    # By type, positional objects win over keyed ones; keys pick exactly.
    assert out.content[0].text == "hi>main+bk@save"  # type: ignore[union-attr]


async def test_injection_by_type_ambiguity_and_subclasses() -> None:
    @tool
    async def f(store: Annotated[Store, Inject()]) -> str:
        return store.name

    assert (await f.invoke({}, deps=Deps(SubStore("sub")))).content[0].text == "sub"  # type: ignore[union-attr]
    with pytest.raises(MissingDependency, match="2 dependencies match"):
        await f.invoke({}, deps=Deps(SubStore("a"), SubStore("b")))
    with pytest.raises(MissingDependency, match="no dependency of type Store"):
        await f.invoke({}, deps=Deps())
    with pytest.raises(MissingDependency, match="no dependency of type Store"):
        f.check_deps(Deps("not a store"))


def test_inject_by_type_needs_a_class() -> None:
    class Proto(Protocol):
        def run(self) -> None: ...

    with pytest.raises(ToolDefinitionError, match="concrete class"):

        @tool
        async def f(p: Annotated[Proto, Inject()]) -> str:
            return ""

    with pytest.raises(ToolDefinitionError, match="concrete class"):

        @tool
        async def g(p: Annotated[list[int], Inject()]) -> str:
            return ""

    @tool
    async def h(p: Annotated[Proto, Inject("proto")]) -> str:
        return ""

    assert h.injected_params == ("p",)


async def test_factory_closes_over_dependencies() -> None:
    def make_tools(store: Store) -> list[Tool]:
        @tool
        async def where() -> str:
            """Name of the store."""
            return store.name

        return [where]

    (where,) = make_tools(Store("factory"))
    assert where.spec.parameters["properties"] == {}
    assert (await where.invoke()).content[0].text == "factory"  # type: ignore[union-attr]


def test_deps_merged_later_keys_win() -> None:
    base = Deps(Store("a"), k=1)
    merged = base.merged(Deps(k=2))
    assert merged.resolve(type_=None, key="k") == 2
    assert base.merged(None) is base


def test_deps_override_replaces_same_type_objects() -> None:
    base = Deps(Store("default"), "unrelated")
    merged = base.merged(Deps(Store("per-run")))
    assert merged.resolve(type_=Store, key=None).name == "per-run"  # type: ignore[attr-defined]
    assert merged.resolve(type_=str, key=None) == "unrelated"
    # A subclass instance replaces its base-class default as well.
    sub = base.merged(Deps(SubStore("sub")))
    assert sub.resolve(type_=Store, key=None).name == "sub"  # type: ignore[attr-defined]


def test_with_policy_tightens_and_refuses_to_loosen() -> None:
    @tool
    async def f() -> str:
        return ""

    g = f.with_policy(side_effect="write", needs_approval=True, timeout_s=5)
    assert g.policy.side_effect is SideEffect.WRITE
    assert g.policy.requires_approval
    assert f.policy.side_effect is SideEffect.READ
    assert g.spec == f.spec
    with pytest.raises(ValueError, match="side_effect write → read"):
        g.with_policy(side_effect="read")
    with pytest.raises(ValueError, match="approval no longer required"):
        g.with_policy(needs_approval=False)
    with pytest.raises(ValueError, match="timeout_s"):
        g.with_policy(timeout_s=10)
    with pytest.raises(ValueError, match="concurrent"):
        g.with_policy(concurrent=True)
    with pytest.raises(ValueError, match="idempotent"):
        g.with_policy(idempotent=True)

    @tool(side_effect="irreversible")
    async def publish() -> str:
        return ""

    with pytest.raises(ValueError, match="approval"):
        publish.with_policy(needs_approval=False)
    assert not publish.with_policy(needs_approval=False, allow_loosen=True).policy.requires_approval


async def test_direct_invoke_context_has_a_call_id() -> None:
    seen: list[ToolCallContext] = []

    @tool
    async def f(ctx: ToolCallContext) -> str:
        seen.append(ctx)
        return ""

    await f.invoke()
    await f.invoke()
    assert seen[0].call_id.startswith("invoke-")
    assert seen[0].call_id != seen[1].call_id


# ----------------------------------------------------------------------- schema ⇔ validator


class Cat(BaseModel):
    kind: Literal["cat"] = "cat"
    meows: int


class Dog(BaseModel):
    kind: Literal["dog"] = "dog"
    barks: int


class Loose(BaseModel):  # default extra="ignore"
    a: int


class Open(BaseModel):
    model_config = ConfigDict(extra="allow")
    a: int


async def test_discriminator_tag_required_and_keyword_dropped() -> None:
    @tool
    async def add_pet(pet: Annotated[Cat | Dog, Field(discriminator="kind")]) -> str:
        return type(pet).__name__

    pet = add_pet.spec.parameters["properties"]["pet"]
    assert "discriminator" not in pet
    assert "$defs" not in str(add_pet.spec.parameters)
    assert [b["required"] for b in pet["oneOf"]] == [["kind", "meows"], ["kind", "barks"]]
    # What qwen3:8b actually sent (see review): now rejected by the schema, consistently.
    with pytest.raises(ToolArgumentError, match="kind"):
        add_pet.validate({"pet": {"meows": 3}})
    assert (await add_pet.invoke({"pet": {"kind": "dog", "barks": 1}})).content[0].text == "Dog"  # type: ignore[union-attr]


def test_nested_models_are_closed_whatever_their_extra_setting() -> None:
    @tool
    async def f(x: Loose, o: Open | None = None) -> str:
        return ""

    with pytest.raises(ToolArgumentError, match=r"x\.zzz: unexpected argument"):
        f.validate({"x": {"a": 1, "zzz": 2}})
    with pytest.raises(ToolArgumentError, match=r"o\.extra: unexpected argument"):
        f.validate({"x": {"a": 1}, "o": {"a": 1, "extra": "y"}})


def test_rejects_non_str_mapping_keys_and_bytes() -> None:
    with pytest.raises(ToolDefinitionError, match="mapping keys must be str"):

        @tool
        async def f(m: dict[int, str]) -> str:
            return ""

    with pytest.raises(ToolDefinitionError, match=r"mapping keys must be str"):

        @tool
        async def g(xs: list[Mapping[float, int]] | None = None) -> str:
            return ""

    with pytest.raises(ToolDefinitionError, match="bytes"):

        @tool
        async def h(blob: bytes) -> str:
            return ""

    with pytest.raises(ToolDefinitionError, match=r"Holder\.data.*bytes"):

        @tool
        async def i(h: Holder) -> str:
            return ""


class Holder(BaseModel):
    data: bytes


class Rich(BaseModel):
    name: str
    tags: set[str] = set()
    pair: tuple[int, str] | None = None


UUID_S = "12345678-1234-5678-1234-567812345678"


class StrictModel(BaseModel):
    """Strict models reject the string forms in Python mode; JSON mode accepts them."""

    model_config = ConfigDict(strict=True)
    d: date
    u: UUID
    c: Mood
    t: tuple[int, str]


class Point2(TypedDict):
    x: int
    y: int


async def _schema_agrees(t: Tool, samples: list[dict[str, Any]]) -> None:
    # The published contract: JSON Schema 2020-12 with format assertions.
    validator = jsonschema.Draft202012Validator(
        t.spec.parameters, format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER
    )
    for sample in samples:
        schema_ok = validator.is_valid(sample)
        batch = await ToolExecutor(Toolset([t])).execute(
            [ToolCallBlock(id="c", name=t.name, arguments=sample)]
        )
        executor_ok = batch.records[0].outcome is not ToolOutcome.INVALID_ARGUMENTS
        assert schema_ok == executor_ok, (t.name, sample, batch.results[0].text)


@pytest.mark.parametrize(
    ("make", "samples"),
    [
        (
            "disc",
            [
                {"pet": {"kind": "cat", "meows": 1}},
                {"pet": {"kind": "dog", "meows": 1}},
                {"pet": {"meows": 3}},
                {"pet": {"kind": "cat", "meows": 1, "x": 1}},
                {},
            ],
        ),
        ("nested", [{"x": {"a": 1}}, {"x": {"a": 1, "zzz": 2}}, {"x": {"a": "1"}}, {"x": {}}]),
        (
            "scalars",
            [
                {"n": 1, "f": 0.5, "s": "abc", "b": True, "lit": "a", "mood": "calm"},
                {"n": "1", "f": 0.5, "s": "abc", "b": True, "lit": "a", "mood": "calm"},
                {"n": 1.5, "f": 0.5, "s": "abc", "b": True, "lit": "a", "mood": "calm"},
                {"n": 1, "f": "0.5", "s": "abc", "b": True, "lit": "a", "mood": "calm"},
                {"n": 1, "f": 1, "s": "ABC", "b": True, "lit": "a", "mood": "calm"},
                {"n": 1, "f": 0.5, "s": "abc", "b": "yes", "lit": "a", "mood": "calm"},
                {"n": 1, "f": 0.5, "s": "abc", "b": 1, "lit": "a", "mood": "calm"},
                {"n": 1, "f": 0.5, "s": "abc", "b": True, "lit": "z", "mood": "calm"},
                {"n": 1, "f": 0.5, "s": "abc", "b": True, "lit": "a", "mood": "angry"},
                {"n": 0, "f": 0.5, "s": "abc", "b": True, "lit": "a", "mood": "calm"},
                {"n": 1, "f": 0.5, "s": "abcdefgh", "b": True, "lit": "a", "mood": "calm"},
            ],
        ),
        (
            "containers",
            [
                {"r": {"name": "a"}},
                {"r": {"name": "a", "tags": ["x", "y"]}},
                {"r": {"name": "a", "tags": ["x", "x"]}},
                {"r": {"name": "a", "pair": [1, "s"]}},
                {"r": {"name": "a", "pair": [1, "s", 3]}},
                {"r": {"name": "a", "pair": ["1", "s"]}},
                {"r": {"name": "a"}, "pts": [{"x": 1, "y": 2}]},
                {"r": {"name": "a"}, "pts": [{"x": 1}]},
                {"r": {"name": "a"}, "pts": [{"x": 1, "y": 2, "z": 3}]},
                {"r": {"name": "a"}, "m": {"k": 1}},
                {"r": {"name": "a"}, "m": {"k": "v"}},
                {"r": {"name": "a"}, "note": None},
                {"r": {"name": "a"}, "note": 3},
                {"r": None},
            ],
        ),
        (
            "dates",
            [
                {"d": "2026-01-01", "u": "12345678-1234-5678-1234-567812345678"},
                {"d": "2026-13-01", "u": "12345678-1234-5678-1234-567812345678"},
                {"d": 20260101, "u": "12345678-1234-5678-1234-567812345678"},
                {"d": "2026-01-01", "u": "not-a-uuid"},
            ],
        ),
        (
            "strict",
            [
                {
                    "m": {"d": "2026-01-01", "u": UUID_S, "c": "calm", "t": [1, "x"]},
                    "d": "2026-01-02",
                },
                {"m": {"d": "2026-01-01", "u": UUID_S, "c": "calm", "t": [1, "x"]}, "d": 3},
                {
                    "m": {"d": "2026-01-01", "u": UUID_S, "c": "angry", "t": [1, "x"]},
                    "d": "2026-01-02",
                },
                {
                    "m": {"d": "2026-01-01", "u": UUID_S, "c": "calm", "t": ["1", "x"]},
                    "d": "2026-01-02",
                },
                {"m": {"d": 20260101, "u": UUID_S, "c": "calm", "t": [1, "x"]}, "d": "2026-01-02"},
            ],
        ),
    ],
)
async def test_schema_accepts_iff_executor_accepts(
    make: str, samples: list[dict[str, Any]]
) -> None:
    if make == "disc":

        @tool
        async def disc(pet: Annotated[Cat | Dog, Field(discriminator="kind")]) -> str:
            return ""

        t = disc
    elif make == "nested":

        @tool
        async def nested(x: Loose) -> str:
            return ""

        t = nested
    elif make == "scalars":

        @tool
        async def scalars(
            n: Annotated[int, Field(ge=1)],
            f: float,
            s: Annotated[str, Field(pattern=r"^[a-z]+$", max_length=5)],
            b: bool,
            lit: Literal["a", "b"],
            mood: Mood,
        ) -> str:
            return ""

        t = scalars
    elif make == "containers":

        @tool
        async def containers(
            r: Rich,
            pts: list[Point2] = [],  # noqa: B006
            m: dict[str, int] | None = None,
            note: str | None = None,
        ) -> str:
            return ""

        t = containers
    elif make == "strict":

        @tool
        async def strict(m: StrictModel, d: Annotated[date, Strict()]) -> str:
            return ""

        t = strict
    else:

        @tool
        async def dates(d: date, u: UUID) -> str:
            return ""

        t = dates
    await _schema_agrees(t, samples)


# ----------------------------------------------------------------------- canonical keys


_KEY_SCRIPT = """
from kit.tools import tool

@tool
async def tag(labels: set[str], frozen: frozenset[int] = frozenset({3, 1, 2})) -> str:
    return ""

v = tag.validate({"labels": ["alpha", "beta", "gamma", "delta", "eps", "zeta"]})
print(tag.idempotency_key(v))
print(tag.canonical_args(v))
"""


def test_idempotency_key_is_stable_across_hash_seeds() -> None:
    root = Path(__file__).resolve().parents[3]
    outputs = set()
    for seed in ("1", "2", "3", "4"):
        proc = subprocess.run(
            [sys.executable, "-c", _KEY_SCRIPT],
            cwd=root,
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.add(proc.stdout)
    assert len(outputs) == 1, outputs
    (out,) = outputs
    assert "['alpha', 'beta', 'delta', 'eps', 'gamma', 'zeta']" in out
    assert "[1, 2, 3]" in out


def test_canonicalize_sorts_sets_recursively() -> None:
    assert canonicalize({"b": {3, 1}, "a": ({"z", "y"}, frozenset())}) == {
        "b": [1, 3],
        "a": [["y", "z"], []],
    }


class Even(BaseModel):
    n: int

    @field_validator("n")
    @classmethod
    def _even(cls, v: int) -> int:
        if v % 2:
            raise ValueError("must be even")
        return v


def test_custom_validators_still_reported_after_the_schema_passes() -> None:
    """Documented residual gap: custom validators are invisible to the schema."""

    @tool
    async def f(e: Even) -> str:
        return ""

    assert jsonschema.Draft202012Validator(f.spec.parameters).is_valid({"e": {"n": 3}})
    with pytest.raises(ToolArgumentError) as info:
        f.validate({"e": {"n": 3}})
    assert info.value.problems == ["e.n: Value error, must be even (got 3)"]


def test_unresolvable_types_raise_tool_definition_error() -> None:
    namespace: dict[str, Any] = {}
    exec(  # a TypedDict whose forward reference cannot be resolved
        "from typing import TypedDict\nclass TD(TypedDict):\n    p: 'Missing'\n",
        namespace,
    )
    td = namespace["TD"]

    async def f(x: Any) -> str:
        return ""

    f.__annotations__ = {"x": td, "return": str}
    with pytest.raises(ToolDefinitionError):
        tool(f)


def test_kit_messages_does_not_import_kit_tools() -> None:
    root = Path(__file__).resolve().parents[3] / "kit" / "messages"
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            assert not any(n == "kit.tools" or n.startswith("kit.tools.") for n in names), path


# ----------------------------------------------------------------------- F1: defaults


class Job(BaseModel):
    request_id: str = PydField(default_factory=lambda: uuid4().hex)
    name: str


class Outer(BaseModel):
    jobs: list[Job]


@dataclasses.dataclass
class Stamped:
    at: datetime = dataclasses.field(default_factory=lambda: datetime.now(UTC))


class StaticDefaults(BaseModel):
    tags: list[str] = PydField(default_factory=list)
    meta: dict[str, int] = PydField(default_factory=dict)
    inner: Rich = PydField(default_factory=lambda: Rich(name="x"))


class FactoryIsModel(BaseModel):
    nested: Loose = PydField(default_factory=Loose.model_construct)


async def _f_annotated(rid: Annotated[str, PydField(default_factory=lambda: uuid4().hex)]) -> str:
    return rid


async def _f_default(when: datetime = PydField(default_factory=datetime.now)) -> str:  # noqa: B008
    return ""


async def _f_nested(job: Job) -> str:
    return ""


async def _f_deep(o: Outer | None = None) -> str:
    return ""


async def _f_dataclass(s: list[Stamped]) -> str:
    return ""


async def _f_lambda_model(s: StaticDefaults) -> str:
    return ""


@pytest.mark.parametrize(
    "fn", [_f_annotated, _f_default, _f_nested, _f_deep, _f_dataclass, _f_lambda_model]
)
def test_non_deterministic_default_factories_are_rejected(fn: Any) -> None:
    with pytest.raises(ToolDefinitionError, match="default_factory") as info:
        tool(fn)
    assert "idempotency key" in str(info.value)


def test_field_default_value_is_honoured() -> None:
    async def f(
        n: int = PydField(3, ge=1),
        tags: list[str] = PydField(default_factory=list),  # noqa: B008
    ) -> str:
        return ""

    t = tool(f)
    assert t.spec.parameters["properties"]["n"] == {"default": 3, "minimum": 1, "type": "integer"}
    assert t.canonical_args(t.validate({})) == {"n": 3, "tags": []}
    with pytest.raises(ToolArgumentError):
        t.validate({"n": 0})


def test_static_default_factories_are_allowed_and_keys_stable() -> None:
    class Opts(BaseModel):
        tags: list[str] = PydField(default_factory=list)
        meta: dict[str, int] = PydField(default_factory=dict)
        loose: Loose | None = None

    @tool(side_effect="write")
    async def g(o: Opts, xs: Annotated[list[int], PydField(default_factory=list)]) -> str:
        return ""

    keys = {g.idempotency_key(g.validate({"o": {}})) for _ in range(3)}
    assert len(keys) == 1


def test_model_class_factory_fields_are_checked() -> None:
    class Base(BaseModel):
        name: str = "x"

    class Derived(Base):
        at: datetime = PydField(default_factory=datetime.now)

    class Holder2(BaseModel):
        # The annotation (Base) is clean; only the factory class carries a clock default.
        inner: Base = PydField(default_factory=Derived)

    async def h(x: Holder2) -> str:
        return ""

    with pytest.raises(ToolDefinitionError, match=r"Derived\.at"):
        tool(h)
