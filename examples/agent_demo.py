"""The demo agent: one small tool-using agent, defined once, run unchanged on every
provider (the exit check "same tool-using agent runs unchanged on 3 providers + Ollama").

The agent is a shop assistant with two deterministic, local, read-only tools:

* ``lookup_item(sku)``: a tiny in-memory catalogue (name, price, weight in kg);
* ``convert_units(value, from_unit, to_unit)``: a mass converter.

The default task needs both items' weights (two independent lookups, which a model can
issue in parallel in one turn) and a conversion, so a correct answer is impossible
without tool calls: 1.25 kg + 2.75 kg = 4.00 kg = **8.82 lb** (converting each item first
gives 2.76 lb + 6.06 lb, the same 8.82).

Nothing here depends on the provider: the caller passes any ``ChatModel`` (a route from
:func:`kit.llm.factory.build_model`, a ``ScriptedModel`` in tests). The prompt is small
(about 300 tokens with the tool definitions) so it fits a local model's default 4,096-token
context. Reasoning effort is left to each model's default.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import Field

from kit.agents import Agent, AgentResult
from kit.llm.adapters.base import ChatModel
from kit.llm.ledger import Ledger
from kit.llm.types import ToolCallBlock, ToolResultBlock
from kit.runtime import Budget, EventSink, RunContext
from kit.tools import ToolError, Toolset, tool

__all__ = [
    "AGENT_NAME",
    "CATALOGUE",
    "DEFAULT_MAX_DOLLARS",
    "EXPECTED_ANSWER",
    "EXPECTED_SKUS",
    "MAX_SECONDS",
    "MAX_TURNS",
    "SYSTEM_PROMPT",
    "TASK",
    "TOOLS",
    "DemoCheck",
    "ToolCallRecord",
    "build_agent",
    "check_result",
    "convert_units",
    "lookup_item",
    "run_demo_agent",
    "tool_calls_of",
]

AGENT_NAME = "shop-assistant"

SYSTEM_PROMPT = (
    "You are a shop assistant for an outdoor-gear shop. Use the tools for every fact and "
    "every unit conversion; never guess a number. When several lookups are independent, "
    "request them together in one turn. Finish with one short sentence that states the "
    "final number."
)

TASK = (
    "What is the combined weight, in pounds, of catalogue items A-100 and B-200? "
    "Round to two decimals."
)

EXPECTED_SKUS = frozenset({"A-100", "B-200"})
EXPECTED_ANSWER = "8.82"
"""(1.25 kg + 2.75 kg) × 2.20462 lb/kg = 8.818 lb."""

MAX_TURNS = 8
MAX_SECONDS = 600.0
DEFAULT_MAX_DOLLARS = Decimal("0.05")


@dataclass(frozen=True)
class Item:
    name: str
    price_eur: Decimal
    weight_kg: Decimal


CATALOGUE: dict[str, Item] = {
    "A-100": Item("Trail backpack 30 L", Decimal("89.00"), Decimal("1.25")),
    "B-200": Item("Two-burner camping stove", Decimal("64.50"), Decimal("2.75")),
    "C-300": Item("Ultralight tent", Decimal("249.00"), Decimal("1.90")),
}

_PER_KG: dict[str, Decimal] = {
    "kg": Decimal(1),
    "g": Decimal("0.001"),
    "lb": Decimal("0.45359237"),  # exact by definition
    "oz": Decimal("0.028349523125"),  # exact by definition
}

MassUnit = Literal["kg", "g", "lb", "oz"]


@tool
async def lookup_item(
    sku: Annotated[str, Field(description="Catalogue SKU, e.g. 'A-100'")],
) -> str:
    """Look up one catalogue item by SKU: its name, price and weight."""
    item = CATALOGUE.get(sku.strip().upper())
    if item is None:
        raise ToolError(f"unknown SKU {sku!r}; known SKUs: {', '.join(sorted(CATALOGUE))}")
    sku = sku.strip().upper()
    return f"{sku}: {item.name}, price EUR {item.price_eur}, weight {item.weight_kg} kg"


@tool
async def convert_units(
    value: Annotated[float, Field(description="The amount to convert")],
    from_unit: MassUnit,
    to_unit: MassUnit,
) -> str:
    """Convert a mass between kg, g, lb and oz (result rounded to two decimals)."""
    amount = Decimal(str(value))
    converted = amount * _PER_KG[from_unit] / _PER_KG[to_unit]
    return f"{_plain(amount)} {from_unit} = {converted.quantize(Decimal('0.01'))} {to_unit}"


def _plain(d: Decimal) -> str:
    text = format(d.normalize(), "f")
    return text if "." in text else f"{text}.0"


TOOLS = Toolset([lookup_item, convert_units])
"""The demo's toolset (deterministic order: by name)."""


def build_agent(
    model: ChatModel,
    *,
    ledger: Ledger,
    max_dollars: Decimal | None = DEFAULT_MAX_DOLLARS,
    max_output_tokens: int | None = None,
    streaming: bool = False,
    sinks: Sequence[EventSink] = (),
) -> Agent:
    """The demo agent on ``model``. Identical for every provider: only the model differs.

    ``ledger`` (indexed by ``invocation_id``, as :func:`kit.llm.factory.build_model` builds
    it) prices the run and enforces ``max_dollars`` (a hard per-run ceiling checked before
    every model call and tool batch); turns and wall-clock time are capped too.
    ``max_output_tokens`` (default: the model's own default) is passed to every provider
    alike."""
    return Agent(
        name=AGENT_NAME,
        model=model,
        system=SYSTEM_PROMPT,
        tools=TOOLS,
        budget=Budget(max_turns=MAX_TURNS, max_seconds=MAX_SECONDS, max_dollars=max_dollars),
        ledger=ledger,
        max_output_tokens=max_output_tokens,
        streaming=streaming,
        sinks=sinks,
    )


async def run_demo_agent(
    model: ChatModel,
    *,
    ledger: Ledger,
    task: str = TASK,
    max_dollars: Decimal | None = DEFAULT_MAX_DOLLARS,
    max_output_tokens: int | None = None,
    sinks: Sequence[EventSink] = (),
    run_id: str | None = None,
) -> AgentResult:
    """Run the demo agent once (non-streaming) and return its result."""
    agent = build_agent(
        model,
        ledger=ledger,
        max_dollars=max_dollars,
        max_output_tokens=max_output_tokens,
        sinks=sinks,
    )
    return await agent.compile().run(task, context=RunContext(run_id=run_id))


# =========================================================================== inspection


@dataclass(frozen=True)
class ToolCallRecord:
    """One tool call of a run with its result (as the model saw it)."""

    turn: int
    """1-based index of the assistant message that made the call."""
    name: str
    arguments: dict[str, object]
    result: str
    is_error: bool

    def __str__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.arguments.items())
        flag = " [error]" if self.is_error else ""
        return f"{self.name}({args}) -> {self.result}{flag}"


def tool_calls_of(result: AgentResult) -> list[ToolCallRecord]:
    """Every tool call in the run's transcript, paired with its result."""
    results: dict[str, ToolResultBlock] = {}
    calls: list[tuple[int, ToolCallBlock]] = []
    turn = 0
    for message in result.transcript:
        if message.role == "assistant":
            turn += 1
            calls.extend((turn, c) for c in message.tool_calls)
        for block in message.content:
            if isinstance(block, ToolResultBlock):
                results[block.tool_call_id] = block
    out = []
    for turn_no, call in calls:
        res = results.get(call.id)
        out.append(
            ToolCallRecord(
                turn=turn_no,
                name=call.name,
                arguments=dict(call.arguments),
                result=res.text if res is not None else "(no result)",
                is_error=res.is_error if res is not None else True,
            )
        )
    return out


@dataclass(frozen=True)
class DemoCheck:
    """Did the run show the intended behaviour? (tool use plus the correct number)"""

    looked_up: frozenset[str]
    converted: bool
    answer_correct: bool
    completed: bool

    @property
    def ok(self) -> bool:
        return (
            self.completed
            and self.answer_correct
            and self.converted
            and self.looked_up >= EXPECTED_SKUS
        )

    def problems(self) -> list[str]:
        out = []
        if not self.completed:
            out.append("the run did not complete")
        if not self.looked_up >= EXPECTED_SKUS:
            out.append(f"looked up {sorted(self.looked_up)}, expected {sorted(EXPECTED_SKUS)}")
        if not self.converted:
            out.append("no successful kg -> lb conversion")
        if not self.answer_correct:
            out.append(f"the answer does not contain {EXPECTED_ANSWER}")
        return out


def check_result(result: AgentResult) -> DemoCheck:
    calls = [c for c in tool_calls_of(result) if not c.is_error]
    looked_up = frozenset(
        str(c.arguments.get("sku", "")).strip().upper() for c in calls if c.name == "lookup_item"
    )
    converted = any(
        c.name == "convert_units"
        and c.arguments.get("from_unit") == "kg"
        and c.arguments.get("to_unit") == "lb"
        for c in calls
    )
    number = re.compile(rf"(?<![\d.]){re.escape(EXPECTED_ANSWER)}(?!\d)")
    return DemoCheck(
        looked_up=looked_up,
        converted=converted,
        answer_correct=bool(number.search(result.text)),
        completed=result.completed,
    )
