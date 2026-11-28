"""Subprocess side of the kill-and-resume tests: one agent step in its own process.

Run as ``python -m tests.postgres.worker '<json args>'`` (cwd: the repo root) with
``SHOWRUNNER_DATABASE_URL`` set. Every invocation builds the agent from scratch (what a
restarted process does), opens the Postgres checkpointer and the ledger JSONL file, and
either starts the run or resumes the thread, then prints one ``STATUS {json}`` line.

The scripted conversation (one model step per turn)::

    turn 1  ask_user("What tone?")              question interrupt  -> pause
    turn 2  lookup("refs") + send_email("crew") send_email needs approval -> pause;
                                                after approval: read segment, then the
                                                side-effecting segment
    turn 3  "Done."                             completed

Every tool body appends a line to the ``effects`` file *before* it may block, so the
parent counts how many times each body really ran across processes.

Arguments (JSON object):
  mode       "run" | "resume"
  thread     thread id
  ledger     path of the ledger JSONL file (restored when it has entries)
  effects    path of the effects file
  answer     resume value: a string (the question's answer) or "approve" (approve all)
  block      "lookup" | "send_email" (block in that tool body after its effect) |
             "model:<n>" (block in the n-th model call, 1-based over the whole run)
  hold       after the step returns (paused / finished), print HOLDING and wait
  fresh_ledger  do NOT restore the ledger (the bug the loop must catch)
  max_dollars   the agent's dollar budget (default 100)

Exit codes: 0 ok, 3 ThreadBusyError, 4 BudgetMeterError.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

from langgraph.types import interrupt

from kit.agents import Agent, AgentApp, ThreadBusyError
from kit.llm.ledger import JsonlSink, Ledger
from kit.llm.pricing import PriceTable, parse_price_data
from kit.llm.types import Request, Role, Usage
from kit.runtime import AGENT_LEDGER_LABELS, Budget, BudgetMeterError, postgres_checkpointer
from kit.testing import ScriptedModel, reply, tool_call
from kit.tools import Toolset, tool

EXIT_BUSY = 3
EXIT_METER = 4

PRICES = {
    "schema_version": 1,
    "models": [
        {
            "provider": "scripted",
            "model": "scripted-model",
            "prices": [
                {
                    "effective_from": "2020-01-01",
                    "source": "https://example.com/scripted",
                    "checked": "2026-11-26",
                    "tokens": {"input": "1000", "output": "2000"},
                }
            ],
        }
    ],
}
USD1 = Usage(input_tokens=1000)
"""Every scripted turn costs exactly $1.00 at the test price."""


def price_table() -> PriceTable:
    return PriceTable.from_files([parse_price_data(PRICES)])


def script() -> list[Any]:
    return [
        reply(tool_calls=[tool_call("ask_user", {"question": "What tone?"}, id="q")], usage=USD1),
        reply(
            tool_calls=[
                tool_call("lookup", {"query": "refs"}, id="l"),
                tool_call("send_email", {"to": "crew"}, id="e"),
            ],
            usage=USD1,
        ),
        reply("Done.", usage=USD1),
    ]


def build_agent(
    model: ScriptedModel,
    *,
    effects: Path,
    block: str | None = None,
    ledger: Ledger | None = None,
    max_dollars: Decimal = Decimal(100),
) -> Agent:
    def effect(line: str) -> None:
        with effects.open("a") as fh:
            fh.write(line + "\n")
        if block == line.split(":")[0]:
            hang(line.split(":")[0])

    @tool(interrupts=True)
    async def ask_user(question: str) -> str:
        """Ask the user a question."""
        answer = interrupt({"question": question})
        return f"user says: {answer}"

    @tool
    async def lookup(query: str) -> str:
        """Look up reference material (read-only)."""
        effect(f"lookup:{query}")
        return f"notes on {query}"

    @tool(side_effect="write", needs_approval=True)
    async def send_email(to: str) -> str:
        """Send an email (side effect, needs approval)."""
        effect(f"send_email:{to}")
        return f"sent to {to}"

    return Agent(
        name="durable",
        model=model,
        system="You are a test agent.",
        tools=Toolset([ask_user, lookup, send_email]),
        ledger=ledger,
        budget=Budget(max_turns=10, max_dollars=max_dollars) if ledger is not None else None,
    )


def hang(where: str) -> None:
    """Block the whole process (event loop included) until the parent kills it."""
    print(f"BLOCKED {where}", flush=True)
    while True:
        time.sleep(60)


def open_ledger(path: Path, *, fresh: bool) -> Ledger:
    table = price_table()
    if fresh:  # the bug: a new process that forgot to restore its ledger
        return Ledger(table=table, index_labels=AGENT_LEDGER_LABELS)
    sink = JsonlSink(path)
    if path.exists() and not sink.is_empty():
        return Ledger.restore(sink, table=table, index_labels=AGENT_LEDGER_LABELS)
    return Ledger(table=table, sinks=[sink], index_labels=AGENT_LEDGER_LABELS)


def status(**fields: Any) -> None:
    print("STATUS " + json.dumps(fields, default=str), flush=True)


async def main(args: dict[str, Any]) -> int:
    effects = Path(args["effects"])
    thread = args["thread"]
    block = args.get("block")
    ledger = open_ledger(Path(args["ledger"]), fresh=bool(args.get("fresh_ledger")))
    try:
        async with postgres_checkpointer() as saver:
            probe = build_agent(ScriptedModel(), effects=effects).compile(saver)
            # Steps already answered on the thread (one assistant message per model turn).
            done = sum(m.role is Role.ASSISTANT for m in (await probe.result(thread)).messages)
            steps = script()
            if block and block.startswith("model:"):
                n = int(block.split(":")[1]) - 1
                steps[n] = lambda _req, where=block: hang(where)
            model = ScriptedModel(steps[done:])
            ledger.attach(model)
            agent = build_agent(
                model,
                effects=effects,
                block=block,
                ledger=ledger,
                max_dollars=Decimal(str(args.get("max_dollars", 100))),
            )
            app = agent.compile(saver)
            try:
                result = await run_step(app, args)
            except ThreadBusyError as exc:
                status(status="busy", error=str(exc))
                return EXIT_BUSY
            except BudgetMeterError as exc:
                status(status="meter_error", error=str(exc))
                return EXIT_METER
            if not result.interrupted:  # a pause legitimately ends on the pending calls
                Request(messages=result.transcript).validate_conversation()
            status(
                status="paused" if result.interrupted else "finished",
                stop=result.stop_reason,
                interrupts=result.interrupts,
                dollars=result.budget.usage.dollars if result.budget else None,
                model_calls=len(model.requests),
            )
            if args.get("hold"):
                print("HOLDING", flush=True)
                hang("holding")
    finally:
        ledger.close()
    return 0


async def run_step(app: AgentApp, args: dict[str, Any]) -> Any:
    thread = args["thread"]
    if args["mode"] == "run":
        return await app.run("Plan the shoot.", thread_id=thread)
    answer = args.get("answer")
    if answer is None:  # continue after a kill
        return await app.resume(thread)
    if answer == "approve":
        pending = await app.result(thread)
        return await app.resume(thread, pending.approve_all("ok"))
    return await app.resume(thread, answer)


if __name__ == "__main__":
    sys.exit(asyncio.run(main(json.loads(sys.argv[1]))))
