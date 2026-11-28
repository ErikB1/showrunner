"""The demo agent twice: on the kit's hand-written loop and on LangGraph's prebuilt
ReAct agent, driven through the same scripted scenarios (``docs/raw-loop-vs-prebuilt.md``).

    uv run python -m examples.raw_loop_vs_prebuilt          # the comparison table, offline

Both agents get the demo's system prompt, task and tool bodies (``lookup_item`` and
``convert_units`` from :mod:`examples.agent_demo`: the same Python functions, wrapped once
for each side). Both are driven by a scripted chat model that plays the same turns
(:data:`SCENARIOS`) with the same token counts per turn, so every difference in the
outcome comes from the agent code, not from a model.

Three columns:

* ``kit``: :class:`kit.agents.Agent` as the demo builds it (budget of 8 turns, the cost
  ledger, the kit's retry wrapper around the model).
* ``prebuilt, defaults``: ``create_react_agent(model, tools, prompt=...)`` with nothing
  else; a checkpointer only where the scenario pauses (``interrupt()`` needs one).
* ``prebuilt, configured``: the same, set up the way the LangGraph / LangChain docs
  describe for each concern: tools with ``handle_tool_error=True``, the model chosen by a
  callable that returns ``model.bind_tools(tools).with_retry(...)``, and
  ``recursion_limit`` set to two graph steps per allowed model turn.

``create_react_agent`` is deprecated in LangGraph 1.x in favour of
``langchain.agents.create_agent`` (the ``langchain`` package, not installed here); this
file uses the version installed with ``langgraph``.

This is the only module of the repository that imports LangChain or ``langgraph.prebuilt``
(an allowed exception in ``tests/unit/test_import_boundaries.py``); nothing imports it.
"""

from __future__ import annotations

import asyncio
import json
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from importlib import metadata
from typing import Any

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.output_parsers.openai_tools import make_invalid_tool_call, parse_tool_call
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.prebuilt import create_react_agent
from langgraph.types import Command, interrupt

from examples.agent_demo import (
    AGENT_NAME,
    MAX_SECONDS,
    MAX_TURNS,
    SYSTEM_PROMPT,
    TASK,
    convert_units,
    lookup_item,
)
from kit.agents import Agent, AgentResult
from kit.llm.ledger import Ledger
from kit.llm.pricing import PriceTable, parse_price_data
from kit.llm.retry import RetryingModel, RetryPolicy
from kit.llm.types import ToolResultBlock, Usage
from kit.runtime import AGENT_LEDGER_LABELS, Budget, RunContext
from kit.testing import ScriptedModel, http_error, reply, tool_call
from kit.tools import ToolError, Toolset, tool

__all__ = [
    "COLUMNS",
    "SCENARIOS",
    "Call",
    "Outcome",
    "Scenario",
    "Turn",
    "comparison_table",
    "run_kit",
    "run_prebuilt",
    "versions",
]

# =========================================================================== the scenarios

INPUT_TOKENS = 300
OUTPUT_TOKENS = 30
"""Every scripted model turn reports these token counts, on both sides."""

FICTIONAL_PRICES = {
    "schema_version": 1,
    "models": [
        {
            "provider": "scripted",
            "model": "scripted-model",
            "prices": [
                {
                    "effective_from": "2020-01-01",
                    "source": "https://example.com/fictional",
                    "checked": "2026-11-28",
                    "verified": False,
                    "note": "Fictional price for the scripted model of this comparison.",
                    "tokens": {"input": "1.00", "output": "5.00"},
                }
            ],
        }
    ],
}
"""The kit's ledger needs a price for every model; this one is made up ($1 / $5 per
million tokens)."""


@dataclass(frozen=True)
class Call:
    """A tool call as the provider sends it: parsed ``args``, or the raw argument text
    (``raw``) when it is not valid JSON."""

    name: str
    args: dict[str, Any] = field(default_factory=dict)
    raw: str | None = None


@dataclass(frozen=True)
class Turn:
    """One model turn: text, tool calls, or a provider failure (``fail``: HTTP status)."""

    text: str = ""
    calls: tuple[Call, ...] = ()
    fail: int | None = None


@dataclass(frozen=True)
class Scenario:
    name: str
    what: str
    turns: tuple[Turn, ...]
    repeat: Callable[[int], Turn] | None = None
    """Turn ``i`` after ``turns``: a model that does not stop calling tools. It gives up
    (:data:`GIVE_UP`) after :data:`ENDLESS_TURNS` turns, a stand-in for "never" that keeps
    the run short: LangGraph's default ``recursion_limit`` (10007 steps,
    ``langgraph/_internal/_config.py``) would allow about 5,000 model turns, and the
    prebuilt agent's run time grows with the square of the turns."""
    order_tool: bool = False
    """Add ``order_item``, an irreversible tool that needs the operator's approval."""

    def turn(self, i: int) -> Turn:
        if i < len(self.turns):
            return self.turns[i]
        if self.repeat is None:
            raise IndexError(f"{self.name}: the script has no turn {i + 1}")
        return self.repeat(i) if i < len(self.turns) + ENDLESS_TURNS else GIVE_UP


ENDLESS_TURNS = 200
GIVE_UP = Turn(text="I give up.")

LOOKUPS = Turn(calls=(Call("lookup_item", {"sku": "A-100"}), Call("lookup_item", {"sku": "B-200"})))
CONVERT = Turn(calls=(Call("convert_units", {"value": 4.0, "from_unit": "kg", "to_unit": "lb"}),))
ANSWER = Turn(text="The two items weigh 8.82 lb together.")

SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        "happy path",
        "two parallel lookups, one conversion, the answer",
        (LOOKUPS, CONVERT, ANSWER),
    ),
    Scenario(
        "malformed tool call",
        "the conversion's arguments arrive as broken JSON; the model then sends them again",
        (
            LOOKUPS,
            Turn(calls=(Call("convert_units", raw='{"value": 4.0, "from_un'),)),
            CONVERT,
            ANSWER,
        ),
    ),
    Scenario(
        "arguments fail the schema",
        "valid JSON, but from_unit 'kilograms' is not one of kg/g/lb/oz",
        (
            LOOKUPS,
            Turn(
                calls=(
                    Call(
                        "convert_units", {"value": 4.0, "from_unit": "kilograms", "to_unit": "lb"}
                    ),
                )
            ),
            CONVERT,
            ANSWER,
        ),
    ),
    Scenario(
        "tool error",
        "a lookup of an unknown SKU raises inside the tool; the model then corrects it",
        (
            Turn(calls=(Call("lookup_item", {"sku": "Z-999"}),)),
            LOOKUPS,
            CONVERT,
            ANSWER,
        ),
    ),
    Scenario(
        "provider error 429",
        "the first model call fails with a rate limit, the second attempt answers",
        (Turn(fail=429), LOOKUPS, CONVERT, ANSWER),
    ),
    Scenario(
        "loop",
        "the model never stops: the same lookup, turn after turn",
        (),
        repeat=lambda i: Turn(calls=(Call("lookup_item", {"sku": "A-100"}),)),
    ),
    Scenario(
        "step limit",
        "the model never stops: a new conversion every turn, so no call repeats",
        (),
        repeat=lambda i: Turn(
            calls=(Call("convert_units", {"value": float(i), "from_unit": "kg", "to_unit": "lb"}),)
        ),
    ),
    Scenario(
        "approval",
        "the model orders an item (irreversible); the operator approves; the run resumes",
        (
            Turn(calls=(Call("order_item", {"sku": "A-100"}),)),
            Turn(text="Ordered A-100."),
        ),
        order_tool=True,
    ),
)

# =========================================================================== outcome


@dataclass
class Outcome:
    stop: str
    """How the run ended: the kit's typed stop reason, or for the prebuilt agent
    ``returned`` / ``raised <Exception>``."""
    answer: str
    model_calls: int
    """Calls the scripted model answered (a failed attempt counts)."""
    tool_results: list[str] = field(default_factory=list)
    """``name: ok`` / ``name: error`` per tool result the model was shown."""
    tokens: tuple[int, int] = (0, 0)
    dollars: str = "-"
    paused: bool = False
    """The run paused for the operator (and was resumed with an approval)."""

    def cell(self) -> str:
        tools = ", ".join(_runs(self.tool_results)) or "none"
        answer = self.answer if len(self.answer) <= 48 else self.answer[:45] + "..."
        paused = "; paused for approval, resumed" if self.paused else ""
        return (
            f"stop: {self.stop}{paused}; answer: {answer!r}; model calls: {self.model_calls}; "
            f"tool results: {tools}; tokens in/out: {self.tokens[0]}/{self.tokens[1]}; "
            f"dollars: {self.dollars}"
        )


def _runs(items: Sequence[str]) -> list[str]:
    """``a, a, a, b`` as ``a x3, b``."""
    out: list[str] = []
    count = 0
    for i, item in enumerate(items):
        count += 1
        if i + 1 == len(items) or items[i + 1] != item:
            out.append(item if count == 1 else f"{item} x{count}")
            count = 0
    return out


# =========================================================================== the kit side


@tool(side_effect="irreversible")
async def order_item(sku: str) -> str:
    """Order one catalogue item by SKU (irreversible: needs the operator's approval)."""
    return f"ordered {sku.strip().upper()}"


def _kit_steps(s: Scenario, n: int) -> list[Any]:
    usage = Usage(input_tokens=INPUT_TOKENS, output_tokens=OUTPUT_TOKENS)
    steps: list[Any] = []
    for i in range(n):
        t = s.turn(i)
        if t.fail is not None:
            steps.append(http_error(t.fail, "rate limited"))
            continue
        calls = [
            tool_call(c.name, c.args, id=f"call_{i}_{j}", arguments_text=c.raw)
            for j, c in enumerate(t.calls)
        ]
        steps.append(reply(t.text or None, tool_calls=calls, usage=usage))
    return steps


async def run_kit(s: Scenario) -> Outcome:
    """The scenario on :class:`kit.agents.Agent`, built as ``examples.agent_demo`` builds
    it (plus ``order_item`` where the scenario needs it)."""
    steps = _kit_steps(s, len(s.turns) + (ENDLESS_TURNS + 1 if s.repeat else 0))
    scripted = ScriptedModel(steps)
    ledger = Ledger(
        table=PriceTable.from_files([parse_price_data(FICTIONAL_PRICES)]),
        index_labels=AGENT_LEDGER_LABELS,
    )
    ledger.attach(scripted)
    model = RetryingModel(scripted, RetryPolicy(max_attempts=3, base_delay=0, jitter="none"))
    tools = Toolset([lookup_item, convert_units, *([order_item] if s.order_tool else [])])
    agent = Agent(
        name=AGENT_NAME,
        model=model,
        system=SYSTEM_PROMPT,
        tools=tools,
        budget=Budget(max_turns=MAX_TURNS, max_seconds=MAX_SECONDS, max_dollars=Decimal("0.05")),
        ledger=ledger,
    )
    app = agent.compile()
    result: AgentResult = await app.run(TASK, context=RunContext(run_id=f"cmp-{s.name}"))
    paused = False
    if result.interrupted:
        paused = True
        result = await app.resume(result.thread_id, result.approve_all("operator approved"))
    totals = ledger.totals()
    tool_results = [
        f"{_kit_tool_name(result, b.tool_call_id)}: {'error' if b.is_error else 'ok'}"
        for m in result.transcript
        for b in m.content
        if isinstance(b, ToolResultBlock)
    ]
    return Outcome(
        stop=str(result.stop_reason.value if result.stop_reason else "paused"),
        answer=result.text,
        model_calls=scripted.calls,
        tool_results=tool_results,
        tokens=(totals.tokens.input, totals.tokens.output),
        dollars=f"${totals.cost.total:.6f} (fictional price)",
        paused=paused,
    )


def _kit_tool_name(result: AgentResult, call_id: str) -> str:
    for m in result.transcript:
        for c in m.tool_calls:
            if c.id == call_id:
                return c.name
    return "?"


# =========================================================================== the prebuilt side


class ScriptedChatModel(BaseChatModel):
    """A LangChain chat model that plays a :class:`Scenario` (the prebuilt side's
    counterpart of :class:`kit.testing.ScriptedModel`). ``bind_tools`` binds the tools'
    OpenAI-format schemas, as provider integrations do."""

    scenario: Scenario
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Any:
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kwargs)

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        i = self.calls
        self.calls += 1
        t = self.scenario.turn(i)
        if t.fail is not None:
            raise RuntimeError(f"HTTP {t.fail}: rate limited")
        message = _lc_message(t, i)
        return ChatResult(generations=[ChatGeneration(message=message)])


def _lc_message(t: Turn, i: int) -> AIMessage:
    """The turn as a provider integration would hand it over: tool calls parsed with
    langchain-core's own ``parse_tool_call``; unparsable arguments become
    ``invalid_tool_calls`` (``make_invalid_tool_call``)."""
    calls, invalid = [], []
    for j, c in enumerate(t.calls):
        raw = {
            "id": f"call_{i}_{j}",
            "type": "function",
            "function": {"name": c.name, "arguments": c.raw or json.dumps(c.args)},
        }
        try:
            calls.append(parse_tool_call(raw, return_id=True))
        except Exception as exc:  # noqa: BLE001 - OutputParserException for broken JSON
            invalid.append(make_invalid_tool_call(raw, str(exc)))
    return AIMessage(
        content=t.text,
        tool_calls=[c for c in calls if c is not None],
        invalid_tool_calls=invalid,
        response_metadata={"model_name": "scripted-model"},
        usage_metadata={
            "input_tokens": INPUT_TOKENS,
            "output_tokens": OUTPUT_TOKENS,
            "total_tokens": INPUT_TOKENS + OUTPUT_TOKENS,
        },
    )


def _lc_tool(kit_tool: Any, *, handle_errors: bool) -> BaseTool:
    """The kit tool's own async function as a LangChain tool. The kit's ``ToolError``
    becomes LangChain's ``ToolException``, the exception LangChain's tool error handling
    is built around."""
    fn = kit_tool.fn

    async def call(**kwargs: Any) -> str:
        try:
            return await fn(**kwargs)
        except ToolError as exc:
            raise ToolException(str(exc)) from exc

    schema = StructuredTool.from_function(coroutine=fn, name=kit_tool.name).args_schema
    return StructuredTool.from_function(
        coroutine=call,
        name=kit_tool.name,
        description=kit_tool.description,
        args_schema=schema,
        handle_tool_error=handle_errors,
    )


async def _lc_order_item(sku: str) -> str:
    """Order one catalogue item by SKU (irreversible: needs the operator's approval)."""
    decision = interrupt({"tool": "order_item", "sku": sku})
    if decision != "approve":
        return f"not ordered: the operator said {decision!r}"
    return f"ordered {sku.strip().upper()}"


async def run_prebuilt(
    s: Scenario, *, configured: bool, recursion_limit: int | None = None
) -> Outcome:
    """The scenario on ``create_react_agent`` (see the module docstring for the two
    set-ups). ``recursion_limit`` overrides both set-ups' limit."""
    model = ScriptedChatModel(scenario=s)
    tools: list[BaseTool] = [
        _lc_tool(lookup_item, handle_errors=configured),
        _lc_tool(convert_units, handle_errors=configured),
    ]
    if s.order_tool:
        tools.append(StructuredTool.from_function(coroutine=_lc_order_item, name="order_item"))
    model_arg: Any = model
    if configured:

        def with_retry(state: Any, runtime: Any) -> Any:
            return model.bind_tools(tools).with_retry(stop_after_attempt=3)

        model_arg = with_retry
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the deprecation warning (see the module docstring)
        agent = create_react_agent(
            model_arg,
            tools,
            prompt=SYSTEM_PROMPT,
            checkpointer=InMemorySaver() if s.order_tool else None,
        )
    usage = UsageMetadataCallbackHandler()  # counts usage_metadata at the model boundary
    config: dict[str, Any] = {
        "configurable": {"thread_id": f"cmp-{s.name}"},
        "callbacks": [usage],
    }
    if configured:
        config["recursion_limit"] = 2 * MAX_TURNS
    if recursion_limit is not None:
        config["recursion_limit"] = recursion_limit
    paused = False
    try:
        state = await agent.ainvoke({"messages": [("user", TASK)]}, config)  # type: ignore[arg-type]
        if state.get("__interrupt__"):
            paused = True
            state = await agent.ainvoke(Command(resume="approve"), config)  # type: ignore[arg-type]
    except (GraphRecursionError, ToolException, RuntimeError) as exc:
        return Outcome(
            stop=f"raised {type(exc).__name__}",
            answer="",
            model_calls=model.calls,
            tokens=_counted(usage),
            dollars=NOT_TRACKED,
        )
    messages: list[BaseMessage] = state["messages"]
    ai = [m for m in messages if isinstance(m, AIMessage)]
    return Outcome(
        stop="returned",
        answer=str(ai[-1].content) if ai else "",
        model_calls=model.calls,
        tool_results=[
            f"{m.name}: {'error' if m.status == 'error' else 'ok'}"
            for m in messages
            if isinstance(m, ToolMessage)
        ],
        tokens=_counted(usage),
        dollars=NOT_TRACKED,
        paused=paused,
    )


NOT_TRACKED = "not tracked (the callback counts tokens only)"


def _counted(handler: UsageMetadataCallbackHandler) -> tuple[int, int]:
    found = list(handler.usage_metadata.values())
    return (sum(u["input_tokens"] for u in found), sum(u["output_tokens"] for u in found))


# =========================================================================== the table

COLUMNS: tuple[tuple[str, Callable[[Scenario], Any]], ...] = (
    ("kit", run_kit),
    ("prebuilt, defaults", lambda s: run_prebuilt(s, configured=False)),
    ("prebuilt, configured", lambda s: run_prebuilt(s, configured=True)),
)


def versions() -> dict[str, str]:
    return {p: metadata.version(p) for p in ("langgraph", "langgraph-prebuilt", "langchain-core")}


async def comparison_table() -> list[tuple[Scenario, dict[str, Outcome]]]:
    rows = []
    for s in SCENARIOS:
        rows.append((s, {name: await run(s) for name, run in COLUMNS}))
    return rows


def render(rows: Sequence[tuple[Scenario, dict[str, Outcome]]]) -> str:
    v = ", ".join(f"{k} {x}" for k, x in versions().items())
    out = [
        "Raw loop (kit) vs LangGraph prebuilt (create_react_agent), scripted model, offline.",
        f"Versions: {v}. Every model turn reports {INPUT_TOKENS} input / {OUTPUT_TOKENS} "
        "output tokens on both sides.",
        "",
    ]
    for s, outcomes in rows:
        out.append(f"## {s.name}: {s.what}")
        out.extend(f"- {name}: {o.cell()}" for name, o in outcomes.items())
        out.append("")
    return "\n".join(out)


def main() -> int:
    print(render(asyncio.run(comparison_table())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
