"""Subprocess side of the media job tests: run a batch of image requests in its own process.

Run as ``python -m tests.postgres.media_worker '<json args>'`` (cwd: the repo root) with
``SHOWRUNNER_DATABASE_URL`` set. Each invocation builds everything from scratch (what a
restarted process does): the Postgres job store, the filesystem artifact store, the
ledger (restored from its JSONL file when that has entries) and a fake image provider
that appends one line per provider call to the ``calls`` file *before* it may block, so
the parent counts real provider calls across processes. Prints one ``STATUS {json}``.

Arguments (JSON object):
  schema     job table schema            artifacts  artifact store directory
  ledger     ledger JSONL path           calls      provider-call log path
  run_id     ledger run label            prompts    list of prompts (one request each)
  parallel   run the requests concurrently (default: one after another)
  block      a prompt: hang inside the provider call for it (prints ``BLOCKED <prompt>``)
  delay_s    sleep this long inside every provider call
  go_file    print ``READY``, then wait until this file exists before starting
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

from kit.artifacts import FilesystemArtifactStore
from kit.llm.ledger import JsonlSink, Ledger
from kit.llm.pricing import PriceTable
from kit.runtime import EventEmitter, MediaJobStarted, MemoryEventSink
from studio.media import FakeImageProvider, JobRunner, MediaRequest, open_job_store

PRICE = Decimal("0.01")


def request(prompt: str) -> MediaRequest:
    return MediaRequest(
        kind="image",
        provider="fake",
        model="fake-image",
        model_version="v1",
        prompt=prompt,
        seed=3,
        width=32,
        height=32,
    )


def open_ledger(path: Path) -> Ledger:
    sink = JsonlSink(path)
    if path.exists() and not sink.is_empty():
        return Ledger.restore(sink, table=PriceTable())
    return Ledger(table=PriceTable(), sinks=[sink])


def hang(where: str) -> None:
    """Block the whole process (event loop included) until the parent kills it."""
    print(f"BLOCKED {where}", flush=True)
    while True:
        time.sleep(60)


async def main(args: dict[str, Any]) -> int:
    calls = Path(args["calls"])
    block = args.get("block")
    delay = float(args.get("delay_s", 0))

    async def on_call(req: MediaRequest) -> None:
        with calls.open("a") as fh:  # noqa: ASYNC230 (tiny test log, must land first)
            fh.write(req.prompt + "\n")
        if req.prompt == block:
            hang(req.prompt)
        if delay:
            await asyncio.sleep(delay)

    provider = FakeImageProvider(price_per_image=PRICE, on_call=on_call)
    events = MemoryEventSink()
    emitter = EventEmitter(
        envelope={
            "run_id": args["run_id"],
            "invocation_id": "keyframes",
            "root_invocation_id": "keyframes",
            "agent": "keyframes",
            "stage": "keyframes",
        },
        seq=0,
        sinks=[events],
    )
    ledger = open_ledger(Path(args["ledger"]))
    try:
        async with open_job_store(schema=args["schema"]) as jobs:
            runner = JobRunner(jobs, FilesystemArtifactStore(args["artifacts"]), ledger)
            if args.get("go_file"):
                print("READY", flush=True)
                while not Path(args["go_file"]).exists():  # noqa: ASYNC110, ASYNC240 (a file barrier)
                    await asyncio.sleep(0.01)
            labels = {"run_id": args["run_id"], "stage": "keyframes"}

            async def one(prompt: str) -> Any:
                result = await runner.run(request(prompt), provider, labels=labels, events=emitter)
                print(f"DONE {prompt}", flush=True)
                return result

            prompts = args["prompts"]
            if args.get("parallel"):
                results = await asyncio.gather(*(one(p) for p in prompts))
            else:
                results = [await one(p) for p in prompts]
        totals = ledger.totals(run_id=args["run_id"])
        print(
            "STATUS "
            + json.dumps(
                {
                    "results": [
                        {
                            "key": r.key,
                            "cache_hit": r.cache_hit,
                            "charged": str(r.charged),
                            "artifact": r.artifact.digest,
                            "attempts": r.attempts,
                        }
                        for r in results
                    ],
                    "provider_calls": provider.calls,
                    "start_reasons": [e.reason for e in events.of_type(MediaJobStarted)],
                    "run_calls": totals.calls,
                    "run_cache_hits": totals.cache_hits,
                    "run_cost": str(totals.cost_total),
                }
            ),
            flush=True,
        )
    finally:
        ledger.close()
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(json.loads(sys.argv[1]))))
