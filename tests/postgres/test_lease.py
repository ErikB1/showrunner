"""The per-thread run lease (a Postgres advisory lock held for the run)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph

from kit.agents import Agent, ThreadBusyError
from kit.runtime import postgres_checkpointer, thread_lease
from kit.testing import ScriptedModel, reply
from tests.postgres.support import DATABASE_URL, Runs, new_thread, ok, requires_postgres

pytestmark = requires_postgres


async def test_lease_is_exclusive_per_thread_and_released_on_exit() -> None:
    thread = new_thread()
    async with (
        postgres_checkpointer(DATABASE_URL) as a,
        postgres_checkpointer(DATABASE_URL) as b,
    ):
        async with a.try_thread_lease(thread) as held:
            assert held
            async with b.try_thread_lease(thread) as second:
                assert not second
            async with b.try_thread_lease(new_thread()) as other:
                assert other  # other threads are independent
        async with b.try_thread_lease(thread) as again:
            assert again


async def test_agent_run_is_refused_while_another_session_holds_the_thread() -> None:
    """The agent app takes the lease itself: a run through another checkpointer (here
    in this process; in another process it is the same lock) gets ThreadBusyError."""
    thread = new_thread()
    async with (
        postgres_checkpointer(DATABASE_URL) as a,
        postgres_checkpointer(DATABASE_URL) as b,
    ):
        app = Agent(name="plain", model=ScriptedModel([reply("hi")])).compile(b)
        async with a.try_thread_lease(thread) as held:
            assert held
            with pytest.raises(ThreadBusyError, match="another process"):
                await app.run("hello", thread_id=thread)
        result = await app.run("hello", thread_id=thread)  # released: runs
        assert result.completed


class _Count(TypedDict):
    n: int


async def test_plain_graph_run_in_thread_lease_refuses_a_second_runner() -> None:
    """``thread_lease`` outside the agent loop: a plain LangGraph graph on the Postgres
    checkpointer (as a pipeline graph would run) gets the same exclusion and error."""
    thread = new_thread()
    entered, release = asyncio.Event(), asyncio.Event()

    async def step(state: _Count) -> dict[str, Any]:
        entered.set()
        await release.wait()
        return {"n": state["n"] + 1}

    builder = StateGraph(_Count)
    builder.add_node("step", step)
    builder.add_edge(START, "step")
    builder.add_edge("step", END)
    config: Any = {"configurable": {"thread_id": thread}}
    async with (
        postgres_checkpointer(DATABASE_URL) as a,
        postgres_checkpointer(DATABASE_URL) as b,
    ):
        graph_a, graph_b = builder.compile(checkpointer=a), builder.compile(checkpointer=b)

        async def first() -> Any:
            async with thread_lease(graph_a.checkpointer, thread):
                return await graph_a.ainvoke({"n": 0}, config)

        running = asyncio.create_task(first())
        await asyncio.wait_for(entered.wait(), 10)
        with pytest.raises(ThreadBusyError, match="another process"):
            async with thread_lease(graph_b.checkpointer, thread):
                pytest.fail("the second runner must not enter")
        release.set()
        assert await running == {"n": 1}
        async with thread_lease(graph_b.checkpointer, thread):  # released: runs
            assert (await graph_b.ainvoke({"n": 5}, config)) == {"n": 6}


def test_second_process_is_refused_while_the_first_runs_and_runs_after_a_kill(
    tmp_path: Path,
) -> None:
    runs = Runs(tmp_path)
    first = runs.start("run", block="model:1")  # holds the thread inside its model call
    first.wait_for("BLOCKED model:1")

    # Its own ledger file: the first worker holds the main one's single-writer lock.
    refused = runs.run("resume", ledger=str(tmp_path / "second.jsonl"))
    assert refused.returncode == 3, (refused.stdout, refused.stderr)
    assert refused.status["status"] == "busy"
    assert "another process" in refused.status["error"]

    first.kill()  # Postgres drops the dead session and its lock
    ok(runs.run("resume"), "paused")  # continues the killed run: now at the question


def test_second_process_runs_after_the_first_exits(tmp_path: Path) -> None:
    runs = Runs(tmp_path)
    ok(runs.run("run"), "paused")  # exited normally: the lease was released
    ok(runs.run("resume", answer="noir"), "paused")
