"""``showrunner mcp``: option errors and a missing database are configuration errors
(exit 2) before anything is served. The server itself is tested end to end in
``tests/postgres/test_mcp_server.py``."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from kit.runtime import DATABASE_URL_ENV
from serve.cli import EXIT_CONFIG, app


def test_without_a_database_it_is_a_configuration_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DATABASE_URL_ENV, raising=False)
    out = CliRunner().invoke(app, ["mcp", "--provider", "offline"])
    assert out.exit_code == EXIT_CONFIG
    assert "cannot open the checkpoint database" in out.output


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--transport", "sse"], "--transport must be 'stdio' or 'http'"),
        (["--max-dollars", "lots"], "--max-dollars must be a non-negative number"),
    ],
)
def test_bad_options(args: list[str], message: str) -> None:
    out = CliRunner().invoke(app, ["mcp", "--provider", "offline", *args])
    assert out.exit_code == EXIT_CONFIG
    assert message in out.output
