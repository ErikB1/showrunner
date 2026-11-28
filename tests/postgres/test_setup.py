"""Opening the checkpointer from several processes at once on a fresh database."""

from __future__ import annotations

import os
import subprocess
import sys
import uuid
from urllib.parse import urlsplit, urlunsplit

from psycopg import Connection, sql

from kit.runtime import DATABASE_URL_ENV
from tests.postgres.support import DATABASE_URL, REPO, requires_postgres

pytestmark = requires_postgres

PROCESSES = 6
TIMEOUT_S = 45

OPEN_AND_RUN = """
import asyncio, os, sys
from kit.agents import Agent
from kit.runtime import postgres_checkpointer
from kit.testing import ScriptedModel, reply

async def main():
    async with postgres_checkpointer(sys.argv[1]) as saver:
        app = Agent(name="setup", model=ScriptedModel([reply("hi")])).compile(saver)
        result = await app.run("x", thread_id=f"setup-{os.getpid()}")
        print("ok", result.text, flush=True)

asyncio.run(main())
"""


def test_concurrent_setup_on_a_fresh_database_finishes() -> None:
    """Regression: waiting for the setup lock inside a statement deadlocked with the
    holder's CREATE INDEX CONCURRENTLY (forever, undetected by Postgres)."""
    name = f"sr_setup_{uuid.uuid4().hex[:12]}"
    url = urlunsplit(urlsplit(DATABASE_URL)._replace(path=f"/{name}"))
    with Connection.connect(DATABASE_URL, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            env = {**os.environ, DATABASE_URL_ENV: url}
            procs = [
                subprocess.Popen(
                    [sys.executable, "-c", OPEN_AND_RUN, url],
                    cwd=REPO,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for _ in range(PROCESSES)
            ]
            outputs: list[tuple[int | None, str, str]] = []
            for proc in procs:
                try:
                    out, err = proc.communicate(timeout=TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    for p in procs:
                        p.kill()
                    raise AssertionError(f"setup did not finish in {TIMEOUT_S}s") from None
                outputs.append((proc.returncode, out, err))
            assert all(rc == 0 and out.strip() == "ok hi" for rc, out, _ in outputs), outputs
        finally:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))
