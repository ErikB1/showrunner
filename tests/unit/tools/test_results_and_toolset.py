"""(content, items) coercion and Toolset ordering / validation / narrowing."""

from __future__ import annotations

import dataclasses
from datetime import date

import pytest
from pydantic import BaseModel

from kit.llm.types import ImageBlock, TextBlock
from kit.tools import (
    NO_OUTPUT_TEXT,
    SideEffect,
    Tool,
    ToolDefinitionError,
    ToolOutput,
    Toolset,
    coerce_output,
    tool,
)

IMG = ImageBlock(url="https://example.invalid/a.png")


class Card(BaseModel):
    title: str
    score: float


@dataclasses.dataclass
class Row:
    b: int
    a: str


# ----------------------------------------------------------------------- coercion


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("hello", [TextBlock(text="hello")]),
        (None, []),
        (TextBlock(text="t"), [TextBlock(text="t")]),
        (IMG, [IMG]),
        (["see:", IMG], [TextBlock(text="see:"), IMG]),
        ({"b": 1, "a": [1, 2]}, [TextBlock(text='{"a":[1,2],"b":1}')]),
        (["a", "b"], [TextBlock(text='["a","b"]')]),
        (Card(title="x", score=0.5), [TextBlock(text='{"score":0.5,"title":"x"}')]),
        (Row(b=1, a="z"), [TextBlock(text='{"a":"z","b":1}')]),
        (42, [TextBlock(text="42")]),
        (True, [TextBlock(text="true")]),
        (date(2026, 1, 2), [TextBlock(text='"2026-01-02"')]),
    ],
)
def test_coerce_plain_values(value: object, expected: list[object]) -> None:
    out = coerce_output(value)
    assert list(out.content) == expected
    assert out.items == ()


def test_coerce_is_deterministic_for_dicts() -> None:
    assert coerce_output({"z": 1, "a": 2}) == coerce_output({"a": 2, "z": 1})


def test_only_tooloutput_carries_items_tuples_are_data() -> None:
    card = Card(title="x", score=1)
    explicit = ToolOutput([IMG, "caption"], items=[card])
    assert coerce_output(explicit) is explicit
    assert explicit.content == (IMG, TextBlock(text="caption"))
    assert ToolOutput.text("x", card).items == (card,)
    # A 2-tuple is plain data, never (content, items).
    assert coerce_output((3, 4)) == ToolOutput("[3,4]")
    assert coerce_output(("first", "second")) == ToolOutput('["first","second"]')
    assert coerce_output(("made 1 card", [card])).items == ()


def test_empty_text_blocks_dropped_from_result_content() -> None:
    assert ToolOutput("").blocks == [TextBlock(text=NO_OUTPUT_TEXT)]
    assert ToolOutput(["", IMG]).blocks == [IMG]


def test_block_tuple_is_content_not_content_items() -> None:
    out = coerce_output((TextBlock(text="a"), IMG))
    assert out.content == (TextBlock(text="a"), IMG)
    assert out.items == ()


def test_empty_content_gets_placeholder_block() -> None:
    assert ToolOutput().blocks == [TextBlock(text=NO_OUTPUT_TEXT)]


def test_unserialisable_value_raises() -> None:
    with pytest.raises((TypeError, ValueError)):
        coerce_output(object())
    with pytest.raises(TypeError):
        ToolOutput([object()])  # type: ignore[list-item]


# ----------------------------------------------------------------------- toolset


def _make(name: str, side_effect: str = "read") -> Tool:
    async def fn() -> str:
        return name

    return tool(name=name, side_effect=side_effect)(fn)


def test_toolset_order_is_by_name_regardless_of_input_order() -> None:
    a, b, c = _make("alpha"), _make("bravo"), _make("charlie")
    one = Toolset([c, a, b])
    two = Toolset([b, c, a])
    assert one.names == ("alpha", "bravo", "charlie")
    assert [s.name for s in one.specs()] == ["alpha", "bravo", "charlie"]
    assert one.specs() == two.specs()
    assert one.fingerprint() == two.fingerprint()
    assert Toolset([a, b]).fingerprint() != one.fingerprint()


def test_toolset_rejects_duplicates_and_non_tools() -> None:
    with pytest.raises(ToolDefinitionError, match="duplicate tool name 'alpha'"):
        Toolset([_make("alpha"), _make("alpha")])
    with pytest.raises(TypeError, match="Tool objects"):
        Toolset(["alpha"])  # type: ignore[list-item]
    with pytest.raises(ToolDefinitionError, match="duplicate"):
        Toolset.union(Toolset([_make("x")]), [_make("x")])
    assert Toolset.union(Toolset([_make("b")]), [_make("a")]).names == ("a", "b")


def test_toolset_access() -> None:
    a = _make("alpha")
    ts = Toolset([a])
    assert "alpha" in ts
    assert "beta" not in ts
    assert ts.get("alpha") is a
    assert ts["alpha"] is a
    assert ts.get("beta") is None
    with pytest.raises(KeyError):
        ts["beta"]
    assert len(ts) == 1
    assert list(ts) == [a]


def test_narrowing_only() -> None:
    full = Toolset([_make("read_a"), _make("write_b", "write"), _make("spend_c", "spend")])
    sub = full.subset(["spend_c", "read_a"])
    assert sub.names == ("read_a", "spend_c")
    with pytest.raises(KeyError, match="cannot add"):
        sub.subset(["write_b"])
    assert full.without(["write_b"]).names == ("read_a", "spend_c")
    with pytest.raises(KeyError):
        full.without(["nope"])
    assert full.read_only().names == ("read_a",)
    assert full.filter(lambda t: t.policy.side_effect is SideEffect.SPEND).names == ("spend_c",)
    # The original is unchanged (immutable).
    assert full.names == ("read_a", "spend_c", "write_b")
    assert not hasattr(full, "add")
