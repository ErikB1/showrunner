"""Kill-and-resume on the Postgres checkpointer: each step of an agent run happens in its
own process (``tests/postgres/worker.py``); a step is killed with SIGKILL at each
interesting point and a **new** process resumes the thread.

The run: turn 1 asks a question (interrupt), turn 2 calls ``lookup`` (read) and
``send_email`` (write, needs approval), turn 3 answers. What each kill point guarantees
is the kit's documented contract (``kit.tools.step``): side-effecting calls are at most
once across a kill; reads are re-run (at least once).
"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from langgraph.types import Interrupt
from psycopg import AsyncConnection

from kit.agents import AgentResult
from kit.llm.types import Request
from kit.runtime import postgres_checkpointer
from kit.testing import ScriptedModel
from tests.postgres.support import DATABASE_URL, Runs, ok, requires_postgres
from tests.postgres.worker import build_agent

pytestmark = requires_postgres

LOST = "may or may not have executed"


async def final(runs: Runs) -> AgentResult:
    """The thread's state, read back in this (third) process; the history validates."""
    async with postgres_checkpointer(DATABASE_URL) as saver:
        app = build_agent(ScriptedModel(), effects=runs.effects).compile(saver)
        result = await app.result(runs.thread)
    Request(messages=result.transcript).validate_conversation()
    return result


def tool_texts(result: AgentResult) -> dict[str, str]:
    """call id -> tool result text, over the whole transcript."""
    return {r.tool_call_id: r.text for m in result.transcript for r in m.tool_results}


async def test_uninterrupted_flow_across_three_processes(tmp_path: Path) -> None:
    runs = Runs(tmp_path)
    ok(runs.run("run"), "paused")
    ok(runs.run("resume", answer="noir"), "paused")
    done = ok(runs.run("resume", answer="approve"), "finished")
    assert done["stop"] == "completed"
    assert runs.effect_counts() == {"lookup:refs": 1, "send_email:crew": 1}
    result = await final(runs)
    assert result.completed
    assert result.text == "Done."
    texts = tool_texts(result)
    assert texts == {"q": "user says: noir", "l": "notes on refs", "e": "sent to crew"}


async def test_kill_while_paused_at_the_question_and_at_the_approval(tmp_path: Path) -> None:
    """A pause is persisted before the process may die: SIGKILL while paused loses
    nothing, and a new process answers it. The approved call runs exactly once."""
    runs = Runs(tmp_path)
    runs.kill_at("run", "HOLDING", hold=True)  # paused at ask_user, then killed
    runs.kill_at("resume", "HOLDING", hold=True, answer="noir")  # paused at the approval
    assert runs.effect_counts() == {}  # nothing ran before the approval
    done = ok(runs.run("resume", answer="approve"), "finished")
    assert done["stop"] == "completed"
    assert runs.effect_counts() == {"lookup:refs": 1, "send_email:crew": 1}
    result = await final(runs)
    assert result.completed
    assert tool_texts(result) == {
        "q": "user says: noir",
        "l": "notes on refs",
        "e": "sent to crew",
    }


async def test_kill_mid_batch_after_the_side_effect_never_reruns_it(tmp_path: Path) -> None:
    """At most once: killed inside ``send_email`` after its effect happened. The new
    process cannot know whether it ran, so the call is answered "may or may not have
    executed" and never re-run; the finished read keeps its real result."""
    runs = Runs(tmp_path)
    ok(runs.run("run"), "paused")
    ok(runs.run("resume", answer="noir"), "paused")
    runs.kill_at("resume", "BLOCKED send_email", answer="approve", block="send_email")
    assert runs.effect_counts() == {"lookup:refs": 1, "send_email:crew": 1}

    done = ok(runs.run("resume"), "finished")  # continue from the last checkpoint
    assert done["stop"] == "completed"
    assert done["model_calls"] == 1  # only turn 3: nothing before it was redone
    assert runs.effect_counts() == {"lookup:refs": 1, "send_email:crew": 1}
    result = await final(runs)
    assert result.completed
    texts = tool_texts(result)
    assert texts["l"] == "notes on refs"
    assert LOST in texts["e"]


async def test_kill_during_a_read_reruns_the_read(tmp_path: Path) -> None:
    """Reads are at least once (documented): killed inside ``lookup``, the read runs
    again on resume; the side-effecting call, which had not started, runs once."""
    runs = Runs(tmp_path)
    ok(runs.run("run"), "paused")
    ok(runs.run("resume", answer="noir"), "paused")
    runs.kill_at("resume", "BLOCKED lookup", answer="approve", block="lookup")
    assert runs.effect_counts() == {"lookup:refs": 1}

    done = ok(runs.run("resume"), "finished")
    assert done["stop"] == "completed"
    assert runs.effect_counts() == {"lookup:refs": 2, "send_email:crew": 1}
    result = await final(runs)
    assert tool_texts(result) == {
        "q": "user says: noir",
        "l": "notes on refs",
        "e": "sent to crew",  # approval was persisted before the kill: not asked again
    }


async def test_kill_between_turns_redoes_only_the_model_call(tmp_path: Path) -> None:
    """Killed during turn 3's model call (the batch of turn 2 is committed): the resume
    calls the model again and runs no tool again."""
    runs = Runs(tmp_path)
    ok(runs.run("run"), "paused")
    ok(runs.run("resume", answer="noir"), "paused")
    runs.kill_at("resume", "BLOCKED model:3", answer="approve", block="model:3")
    assert runs.effect_counts() == {"lookup:refs": 1, "send_email:crew": 1}

    done = ok(runs.run("resume"), "finished")
    assert done["stop"] == "completed"
    assert done["model_calls"] == 1
    assert runs.effect_counts() == {"lookup:refs": 1, "send_email:crew": 1}
    result = await final(runs)
    assert result.completed
    assert result.turns == 3
    assert tool_texts(result)["e"] == "sent to crew"


async def test_state_is_readable_by_another_process_through_the_strict_serializer(
    tmp_path: Path,
) -> None:
    """The checkpoints written by a killed worker load in this process with the strict
    serializer (no pickle, only LangGraph's safe msgpack types) and are plain JSON."""
    runs = Runs(tmp_path)
    runs.kill_at("run", "HOLDING", hold=True)
    config: Any = {"configurable": {"thread_id": runs.thread}}
    async with postgres_checkpointer(DATABASE_URL) as saver:
        tuples = [t async for t in saver.alist(config)]
    async with await AsyncConnection.connect(DATABASE_URL) as conn:
        cur = await conn.execute(
            "SELECT type FROM checkpoint_blobs WHERE thread_id = %s "
            "UNION SELECT type FROM checkpoint_writes WHERE thread_id = %s",
            (runs.thread, runs.thread),
        )
        types = {row[0] for row in await cur.fetchall()}
    assert tuples
    assert types <= {"msgpack", "json", "empty", "null"}, types  # never "pickle"
    for t in tuples:
        json.dumps(t.checkpoint["channel_values"])  # plain JSON state, nothing else
    latest = tuples[0]
    interrupts = [v for _, ch, v in latest.pending_writes or [] if ch == "__interrupt__"]
    assert len(interrupts) == 1
    (pending,) = interrupts[0]
    assert isinstance(pending, Interrupt)
    assert pending.value == {"question": "What tone?"}
    messages = latest.checkpoint["channel_values"]["agent_messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]


async def test_restored_ledger_continues_the_dollar_budget(tmp_path: Path) -> None:
    """Each process restores the ledger JSONL file, so the $2 budget counts the $1 turns
    of the earlier (killed) processes: the third process trips it before doing anything
    instead of starting from $0."""
    runs = Runs(tmp_path)
    runs.kill_at("run", "HOLDING", hold=True, max_dollars=2)  # turn 1: $1
    runs.kill_at("resume", "HOLDING", hold=True, answer="noir", max_dollars=2)  # turn 2: $1
    done = ok(runs.run("resume", answer="approve", max_dollars=2), "finished")
    assert done["stop"] == "budget_dollars"
    assert Decimal(done["dollars"]) == Decimal(2)
    assert runs.effect_counts() == {}  # the budget stopped the batch before it ran
    entries = [json.loads(line) for line in runs.ledger.read_text().splitlines()]
    assert len(entries) == 2
    result = await final(runs)
    assert result.stop_reason == "budget_dollars"
    assert tool_texts(result)["e"].startswith("Not executed: the dollars budget ran out")


async def test_a_ledger_not_restored_after_a_restart_fails_fast(tmp_path: Path) -> None:
    runs = Runs(tmp_path)
    runs.kill_at("run", "HOLDING", hold=True)
    refused = runs.run("resume", answer="noir", fresh_ledger=True)
    assert refused.returncode == 4, (refused.stdout, refused.stderr)
    assert refused.status["status"] == "meter_error"
    assert "The ledger was probably not restored after a restart" in refused.status["error"]
    assert "Ledger.restore(sink)" in refused.status["error"]
    # Nothing was recorded by the refused attempt; with the ledger restored it continues.
    ok(runs.run("resume", answer="noir"), "paused")
    done = ok(runs.run("resume", answer="approve"), "finished")
    assert Decimal(done["dollars"]) == Decimal(3)
