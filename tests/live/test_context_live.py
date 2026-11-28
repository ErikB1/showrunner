"""LIVE: context management on Ollama ``qwen3:8b`` with its 4,096-token window.

Skipped unless ``SHOWRUNNER_LIVE_OLLAMA=1``; the default ``pytest`` run stays offline::

    SHOWRUNNER_LIVE_OLLAMA=1 uv run pytest tests/live/test_context_live.py -v -s

One tool-using agent reads a report page by page (``fetch_page``, each page about 500
tokens of numbers, which the adapter's token floor counts almost exactly, so its context
guard sees an overflow before sending it). Without a context policy the conversation
outgrows the window and the run stops on the guard (``context_length``); with one, old
pages are cleared and older turns compacted, and the run answers. Prints, per run: the
stop, the model calls, the context edits, and per call the estimated vs reported input
tokens (the token count's accuracy on qwen3:8b).
"""

from __future__ import annotations

import os
import statistics

import pytest

from kit.agents import Agent, AgentResult, StopReason
from kit.context import CharEstimate, ContextPolicy
from kit.llm.adapters.openai_compat import OpenAICompatAdapter
from kit.llm.ledger import Ledger
from kit.llm.types import Request
from kit.runtime import (
    AGENT_LEDGER_LABELS,
    Budget,
    ContextCleared,
    ContextCompacted,
    Event,
    EventSink,
    MemoryEventSink,
    ModelCallFinished,
    ModelCallStarted,
)
from kit.tools import Toolset, tool

LIVE = os.environ.get("SHOWRUNNER_LIVE_OLLAMA") == "1"
BASE_URL = os.environ.get("SHOWRUNNER_OLLAMA_URL", "http://127.0.0.1:11434/v1")
MODEL = os.environ.get("SHOWRUNNER_OLLAMA_MODEL", "qwen3:8b")
PAGES = 10
MAX_OUT = 768

pytestmark = pytest.mark.skipif(not LIVE, reason="set SHOWRUNNER_LIVE_OLLAMA=1 to run")

SYSTEM = (
    "You read a report with the fetch_page tool. Call fetch_page with n=0, then n=1, and "
    "so on, exactly one call per turn, until you have read every page. Then answer with "
    "the code printed on the last page, and nothing else."
)
TASK = f"The report has {PAGES} pages (n=0 to n={PAGES - 1}). What code is on the last page?"


def page(n: int) -> str:
    readings = " ".join(f"{(n * 7919 + i * 104729) % 100000:05d}" for i in range(100))
    code = f"CODE-{n * 37 + 11:04d}" if n == PAGES - 1 else "no code on this page"
    return f"page {n} of {PAGES - 1}: {code}. Sensor readings: {readings}"


@tool
async def fetch_page(n: int) -> str:
    """Fetch page n of the report (0-based)."""
    if not 0 <= n < PAGES:
        return f"there is no page {n}; pages are 0 to {PAGES - 1}"
    return page(n)


class Recording:
    """The default estimate, remembering the raw (uncorrected) count of each model call:
    the last count before a ``ModelCallStarted`` (it is also an event sink)."""

    def __init__(self) -> None:
        self.base = CharEstimate()
        self.last = 0
        self.raw: list[int] = []

    def count(self, request: Request) -> int:
        self.last = self.base.count(request)
        return self.last

    def write(self, event: Event) -> None:
        if isinstance(event, ModelCallStarted):
            self.raw.append(self.last)


@pytest.fixture(autouse=True)
def _block_network() -> None:
    """Overrides the suite-wide guard for this module only (it is skipped unless opted in)."""


async def read_report(
    policy: ContextPolicy | None, *sinks: EventSink
) -> tuple[AgentResult, MemoryEventSink, Ledger]:
    model = OpenAICompatAdapter.for_ollama(MODEL, base_url=BASE_URL)
    ledger = Ledger(index_labels=AGENT_LEDGER_LABELS)
    ledger.attach(model)
    events = MemoryEventSink()
    agent = Agent(
        name="report-reader",
        model=model,
        system=SYSTEM,
        tools=Toolset([fetch_page]),
        effort="none",  # qwen3 would otherwise think through its output budget
        max_output_tokens=MAX_OUT,
        budget=Budget(max_turns=3 * PAGES, max_seconds=600),
        context_policy=policy,
        sinks=[events, *sinks],
    )
    return await agent.run(TASK), events, ledger


def report(name: str, result: AgentResult, events: MemoryEventSink, ledger: Ledger) -> None:
    started = events.of_type(ModelCallStarted)
    finished = events.of_type(ModelCallFinished)
    print(f"\n=== {name}: stop {result.stop_reason} ({result.stop.detail if result.stop else ''})")
    print(f"answer: {result.text[:120]!r}")
    print(f"turns {result.turns}, ledger calls {len(ledger.entries)}")
    for e in events.of_type(ContextCleared):
        print(
            f"  turn {e.turn}: cleared {len(e.message_ids)} result(s): {e.tokens_before} -> "
            f"{e.tokens_after} est. tokens (trigger {e.trigger}, goal {e.goal})"
        )
    for e in events.of_type(ContextCompacted):
        print(
            f"  turn {e.turn}: compacted {len(e.message_ids)} message(s) into "
            f"{e.summary_chars} chars: {e.tokens_before} -> {e.tokens_after} est. tokens; "
            f"summary call {e.usage.total_input_tokens} in / {e.usage.output_tokens} out"
        )
    pairs = [
        (s.turn, s.input_tokens_estimate, f.usage.total_input_tokens)
        for s, f in zip(started, finished, strict=False)
        if s.input_tokens_estimate and f.usage.total_input_tokens
    ]
    for turn, est, rep in pairs:
        print(f"  call {turn}: estimate {est}, reported {rep} ({(est - rep) / rep:+.1%})")


def spread(errors: list[float]) -> str:
    return f"median {statistics.median(errors):+.1%}, range {min(errors):+.1%}..{max(errors):+.1%}"


async def test_the_policy_keeps_a_long_tool_run_inside_the_window() -> None:
    bare, bare_events, bare_ledger = await read_report(None)
    report("no policy", bare, bare_events, bare_ledger)
    assert bare.stop_reason is StopReason.CONTEXT_LENGTH

    counter = Recording()
    result, events, ledger = await read_report(ContextPolicy(counter=counter), counter)
    report("with policy", result, events, ledger)
    started = events.of_type(ModelCallStarted)
    finished = events.of_type(ModelCallFinished)
    raw_errors = [
        (raw - f.usage.total_input_tokens) / f.usage.total_input_tokens
        for raw, f in zip(counter.raw, finished, strict=False)
        if f.usage.total_input_tokens
    ]
    est_errors = [
        ((s.input_tokens_estimate or 0) - f.usage.total_input_tokens) / f.usage.total_input_tokens
        for s, f in zip(started[1:], finished[1:], strict=False)
        if f.usage.total_input_tokens
    ]
    if raw_errors:
        print(f"raw estimate error over {len(raw_errors)} calls: {spread(raw_errors)}")
    if est_errors:
        print(f"corrected estimate error over {len(est_errors)} calls (2+): {spread(est_errors)}")
    assert events.of_type(ContextCleared) or events.of_type(ContextCompacted)
    assert result.completed, result.stop
    assert f"CODE-{(PAGES - 1) * 37 + 11:04d}" in result.text
