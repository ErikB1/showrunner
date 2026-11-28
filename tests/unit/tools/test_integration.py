"""Tools end to end: ScriptedModel → executor → history, and approval via LangGraph interrupt()."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from kit.llm.types import Message, Request, StopReason, ToolCallBlock
from kit.messages import repair_tool_calls
from kit.testing import ScriptedModel, expect, reply, tool_call
from kit.tools import (
    ApprovalRequest,
    DecisionLike,
    ToolError,
    ToolExecutor,
    ToolOutcome,
    Toolset,
    tool,
)


@tool
async def get_weather(city: str, unit: Literal["c", "f"] = "c") -> str:
    """Current weather for a city."""
    if city == "Atlantis":
        raise ToolError(f"unknown city {city!r}")
    return f"18°{unit.upper()} in {city}"


@tool
async def get_time(city: str) -> str:
    """Local time in a city."""
    return f"12:00 in {city}"


async def test_scripted_parallel_tool_calls_round_trip() -> None:
    toolset = Toolset([get_weather, get_time])

    def results_answer_calls(req: Request) -> None:
        tool_msg = req.messages[-1]
        assert tool_msg.role == "tool"
        assert [r.tool_call_id for r in tool_msg.tool_results] == ["w1", "t1", "w2", "x1"]
        assert [r.is_error for r in tool_msg.tool_results] == [False, False, True, True]

    model = ScriptedModel(
        [
            reply(
                "Let me check.",
                tool_calls=[
                    tool_call("get_weather", {"city": "Paris"}, id="w1"),
                    tool_call("get_time", {"city": "Paris"}, id="t1"),
                    tool_call("get_weather", {"city": "Atlantis"}, id="w2"),
                    tool_call("get_time", {"town": "Paris"}, id="x1"),
                ],
            ),
            expect(results_answer_calls, reply("It is 18°C and noon in Paris.")),
        ]
    )
    history = [Message.user("Weather and time in Paris? And Atlantis?")]
    first = await model.complete(Request(messages=history, tools=toolset.specs()))
    assert first.stop_reason is StopReason.TOOL_USE

    batch = await ToolExecutor(toolset).execute(first.message)
    assert batch.message is not None
    history += [first.message, batch.message]
    Request(messages=history).validate_conversation()

    final = await model.complete(Request(messages=history, tools=toolset.specs()))
    assert final.text == "It is 18°C and noon in Paris."
    assert model.requests[0].tools == toolset.specs()
    assert [r.outcome for r in batch.records] == [
        ToolOutcome.OK,
        ToolOutcome.OK,
        ToolOutcome.TOOL_ERROR,
        ToolOutcome.INVALID_ARGUMENTS,
    ]
    model.assert_exhausted()


async def test_interrupted_turn_is_repaired_then_accepted() -> None:
    """Process died after the assistant turn: repair answers the calls, the model accepts it."""
    toolset = Toolset([get_weather])
    model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("get_weather", {"city": "Rome"}, id="w")]),
            reply("Sorry, let me try again later."),
        ]
    )
    history = [Message.user("Weather in Rome?")]
    first = await model.complete(Request(messages=history, tools=toolset.specs()))
    history.append(first.message)  # ... and the process is killed here
    repaired = repair_tool_calls(history)
    assert [a.kind for a in repaired.actions] == ["synthesized_result"]
    final = await model.complete(Request(messages=repaired.messages, tools=toolset.specs()))
    assert final.text.startswith("Sorry")


# ----------------------------------------------------------------------- LangGraph interrupt


class State(TypedDict):
    calls: list[dict[str, Any]]
    results: list[dict[str, Any]]


async def test_langgraph_interrupt_approval_pauses_before_any_call_and_resumes_once() -> None:
    ran: list[str] = []

    @tool
    async def look(q: str) -> str:
        ran.append(f"look {q}")
        return "seen"

    @tool(side_effect="irreversible")
    async def publish(video: str) -> str:
        ran.append(f"publish {video}")
        return "published"

    async def approver(reqs: list[ApprovalRequest]) -> Mapping[str, DecisionLike]:
        return interrupt([r.model_dump(mode="json") for r in reqs])

    executor = ToolExecutor(Toolset([look, publish]), approver=approver)

    async def tools_node(state: State) -> dict[str, Any]:
        calls = [ToolCallBlock.model_validate(c) for c in state["calls"]]
        batch = await executor.execute(calls)
        return {"results": [r.model_dump(mode="json") for r in batch.results]}

    builder = StateGraph(State)
    builder.add_node("tools", tools_node)
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config: Any = {"configurable": {"thread_id": "t1"}}

    calls = [
        ToolCallBlock(id="l", name="look", arguments={"q": "x"}).model_dump(mode="json"),
        ToolCallBlock(id="p", name="publish", arguments={"video": "v1"}).model_dump(mode="json"),
    ]
    first = await graph.ainvoke({"calls": calls, "results": []}, config)
    interrupts = first["__interrupt__"]
    assert [r["call_id"] for r in interrupts[0].value] == ["p"]
    assert interrupts[0].value[0]["arguments"] == {"video": "v1"}
    assert ran == []  # paused before anything ran

    request = interrupts[0].value[0]  # the UI echoes the key back with the decision
    resume = {"p": {"approved": True, "idempotency_key": request["idempotency_key"]}}
    final = await graph.ainvoke(Command(resume=resume), config)
    assert ran == ["look x", "publish v1"]  # each exactly once
    assert [r["tool_call_id"] for r in final["results"]] == ["l", "p"]
    assert not any(r["is_error"] for r in final["results"])
