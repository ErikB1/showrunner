"""Helpers for the Postgres-backed tests: the opt-in switch and worker subprocesses."""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from kit.runtime import DATABASE_URL_ENV

DATABASE_URL = os.environ.get(DATABASE_URL_ENV, "")
REPO = Path(__file__).resolve().parents[2]

requires_postgres = pytest.mark.skipif(
    not DATABASE_URL,
    reason=f"set {DATABASE_URL_ENV} to run the Postgres tests (docker compose up -d db)",
)

LINE_TIMEOUT_S = 30.0


def new_thread() -> str:
    return f"pg-test-{uuid.uuid4().hex}"


class Worker:
    """One ``tests.postgres.worker`` process; a thread collects its stdout lines."""

    def __init__(self, proc: subprocess.Popen[str]) -> None:
        self.proc = proc
        self.lines: list[str] = []
        self._queue: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self._queue.put(line.rstrip("\n"))
        self._queue.put(None)  # EOF

    def wait_for(self, prefix: str, timeout: float = LINE_TIMEOUT_S) -> str:
        """Wait for a stdout line starting with ``prefix`` (fails on exit / timeout)."""
        deadline = time.monotonic() + timeout
        while True:
            try:
                line = self._queue.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                self.kill()
                pytest.fail(f"worker printed no {prefix!r} line in {timeout}s: {self.lines}")
            if line is None:
                self.proc.wait()
                stderr = self.proc.stderr.read() if self.proc.stderr else ""
                pytest.fail(
                    f"worker exited ({self.proc.returncode}) before {prefix!r}: "
                    f"{self.lines}\n{stderr}"
                )
            self.lines.append(line)
            if line.startswith(prefix):
                return line

    def kill(self) -> None:
        """SIGKILL: no cleanup code runs in the worker."""
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGKILL)
        self.proc.wait(timeout=LINE_TIMEOUT_S)


@dataclass(frozen=True)
class Outcome:
    returncode: int
    status: dict[str, Any]
    stdout: str
    stderr: str


class Runs:
    """Worker invocations sharing one thread, ledger file and effects file."""

    def __init__(self, tmp: Path, thread: str | None = None) -> None:
        self.thread = thread or new_thread()
        self.ledger = tmp / "ledger.jsonl"
        self.effects = tmp / "effects.txt"

    def args(self, mode: str, **extra: Any) -> dict[str, Any]:
        return {
            "mode": mode,
            "thread": self.thread,
            "ledger": str(self.ledger),
            "effects": str(self.effects),
            **extra,
        }

    def _popen(self, mode: str, **extra: Any) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [sys.executable, "-m", "tests.postgres.worker", json.dumps(self.args(mode, **extra))],
            cwd=REPO,
            env={**os.environ, DATABASE_URL_ENV: DATABASE_URL},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def start(self, mode: str, **extra: Any) -> Worker:
        """A worker running in the background."""
        return Worker(self._popen(mode, **extra))

    def run(self, mode: str, **extra: Any) -> Outcome:
        """A worker run to its exit."""
        proc = self._popen(mode, **extra)
        try:
            stdout, stderr = proc.communicate(timeout=LINE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            pytest.fail(f"worker did not exit in {LINE_TIMEOUT_S}s")
        status = next(
            (
                json.loads(line.removeprefix("STATUS "))
                for line in stdout.splitlines()
                if line.startswith("STATUS ")
            ),
            {},
        )
        return Outcome(proc.returncode, status, stdout, stderr)

    def kill_at(self, mode: str, marker: str, **extra: Any) -> list[str]:
        """Start a worker, wait until it prints ``marker``, SIGKILL it."""
        worker = self.start(mode, **extra)
        worker.wait_for(marker)
        worker.kill()
        return worker.lines

    def effect_counts(self) -> dict[str, int]:
        if not self.effects.exists():
            return {}
        counts: dict[str, int] = {}
        for line in self.effects.read_text().splitlines():
            counts[line] = counts.get(line, 0) + 1
        return counts


def ok(outcome: Outcome, status: str) -> dict[str, Any]:
    """Assert a worker exited cleanly with ``status``; return its STATUS fields."""
    assert outcome.returncode == 0, (outcome.stdout, outcome.stderr)
    assert outcome.status.get("status") == status, (outcome.status, outcome.stderr)
    return outcome.status
