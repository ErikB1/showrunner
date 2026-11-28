"""Terminal summary: which agent-demo runs were replays, and of what kind of cassette."""

from __future__ import annotations

from typing import Any

from tests.integration.demo_cassettes import REPLAYED


def pytest_terminal_summary(terminalreporter: Any) -> None:
    if not REPLAYED:
        return
    terminalreporter.section("agent-demo runs REPLAYED from cassettes (not live runs)")
    for provider, source, recorded_at in sorted(set(REPLAYED)):
        if source == "recorded":
            what = f"recorded live on {recorded_at or 'an unknown date'}"
        else:
            what = "AUTHORED BY HAND from the provider docs; never run live (needs a re-record)"
        terminalreporter.write_line(f"{provider}: {what}")
