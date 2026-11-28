"""Reports contract fixtures authored from docs and scenarios skipped by declaration."""

from __future__ import annotations

from typing import Any

from tests.contract.harness import AUTHORED_FIXTURES, CAPABILITY_SKIPS, DECLARED_SKIPS


def pytest_terminal_summary(terminalreporter: Any) -> None:
    if AUTHORED_FIXTURES:
        terminalreporter.section("contract fixtures authored from docs (need a live re-record)")
        for provider, scenario, notes in sorted(set(AUTHORED_FIXTURES)):
            suffix = f"  ({notes})" if notes else ""
            terminalreporter.write_line(f"{provider}/{scenario}{suffix}")
    if CAPABILITY_SKIPS:
        terminalreporter.section("contract scenarios skipped by declared capabilities")
        for provider, scenario, reason in sorted(set(CAPABILITY_SKIPS)):
            terminalreporter.write_line(f"{provider}/{scenario}: {reason}")
    if DECLARED_SKIPS:
        terminalreporter.section("contract scenarios skipped by provider declaration")
        for provider, scenario, reason in sorted(set(DECLARED_SKIPS)):
            terminalreporter.write_line(f"{provider}/{scenario}: {reason}")
