"""Shared fixtures for the agent-loop tests: tools with call counters, agent builders,
and the "history validates and the next run on the thread continues" check."""

from __future__ import annotations

from collections import Counter
from typing import Any

from kit.agents import Agent, AgentApp, AgentResult, StopReason
from kit.llm.types import Request
from kit.runtime import MemoryEventSink
from kit.testing import ScriptedModel, reply
from kit.tools import ToolOutput, Toolset, tool

RAN: Counter[str] = Counter()
"""How many times each side-effecting tool body actually ran (reset per test)."""


@tool
async def lookup(query: str) -> str:
    """Look something up (read-only)."""
    RAN["lookup"] += 1
    return f"result for {query}"


@tool(side_effect="write")
async def save_note(text: str) -> ToolOutput:
    """Save a note (writes state)."""
    RAN["save_note"] += 1
    return ToolOutput(f"saved {text!r}", items=[{"note": text}])


@tool(side_effect="irreversible")
async def publish(title: str) -> str:
    """Publish (irreversible, needs approval)."""
    RAN["publish"] += 1
    return f"published {title}"


def toolset(*extra: Any) -> Toolset:
    return Toolset([lookup, save_note, publish, *extra])


def make_agent(
    model: ScriptedModel, *, sinks: Any = (), tools: Toolset | None = None, **kw: Any
) -> Agent:
    return Agent(
        name=kw.pop("name", "tester"),
        model=model,
        system=kw.pop("system", "You are a test agent."),
        tools=tools if tools is not None else (None if "executor" in kw else toolset()),
        sinks=sinks,
        **kw,
    )


def assert_valid(result: AgentResult) -> None:
    """The run's history passes the provider-side conversation check."""
    Request(messages=result.transcript).validate_conversation()


async def assert_continues(
    app: AgentApp, result: AgentResult, model: ScriptedModel, step: Any = None
) -> AgentResult:
    """A later run on the same thread works on the history this run left behind."""
    assert_valid(result)
    model.add(step if step is not None else reply("continuing fine"))
    nxt = await app.run("and now?", thread_id=result.thread_id)
    assert nxt.stop_reason is StopReason.COMPLETED, nxt.stop
    if step is None:
        assert nxt.text == "continuing fine"
    assert_valid(nxt)
    # The model received the whole previous history plus the new question.
    sent = model.requests[-1].messages
    assert len(sent) >= len(result.transcript) + 1
    return nxt


def sink() -> MemoryEventSink:
    return MemoryEventSink()
