"""Architecture rules enforced by scanning imports (AST, no module execution).

* ``kit/`` is a standalone kit: it never imports ``studio``, ``evals``, ``serve`` or
  ``examples``.
* Plan framing decision 1: LangGraph is used for orchestration only. No LangChain chat
  models / message types (``langchain*``) and no LangGraph prebuilt agents
  (``langgraph.prebuilt``: ``ToolNode``, ``create_react_agent``) anywhere in our code.
  One exception, on purpose: the comparison example of ``docs/raw-loop-vs-prebuilt.md``
  (``examples/raw_loop_vs_prebuilt.py`` and its test) builds the demo agent on the
  prebuilt agent to compare the two; nothing else may import it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OUR_PACKAGES = ("kit", "studio", "evals", "serve", "examples", "tests")
APP_PACKAGES = ("studio", "evals", "serve", "examples")


def imported_modules(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend((node.lineno, a.name) for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.extend((node.lineno, f"{node.module}.{a.name}") for a in node.names)
            found.append((node.lineno, node.module))
    return found


def python_files(*packages: str) -> list[Path]:
    return sorted(p for pkg in packages for p in (ROOT / pkg).rglob("*.py"))


def banned_imports(path: Path, banned: tuple[str, ...]) -> list[tuple[int, str]]:
    return [
        (lineno, mod)
        for lineno, mod in imported_modules(path)
        if any(mod == b or mod.startswith(b + ".") for b in banned)
    ]


def violations(files: list[Path], banned: tuple[str, ...]) -> list[str]:
    return sorted(
        {
            f"{f.relative_to(ROOT)}:{lineno} imports {mod}"
            for f in files
            for lineno, mod in banned_imports(f, banned)
        }
    )


def test_kit_is_scanned() -> None:
    files = python_files("kit")
    assert any(f.name == "types.py" for f in files)


def test_kit_never_imports_app_packages() -> None:
    assert violations(python_files("kit"), APP_PACKAGES) == []


COMPARISON = (
    ROOT / "examples" / "raw_loop_vs_prebuilt.py",
    ROOT / "tests" / "integration" / "test_raw_loop_vs_prebuilt.py",
)
"""The comparison note's example and its test: the only files allowed to use LangChain
and the prebuilt agent."""


def test_no_langchain_or_prebuilt_agents() -> None:
    banned = ("langchain", "langchain_core", "langchain_community", "langgraph.prebuilt")
    skip = {Path(__file__).resolve(), *COMPARISON}
    files = [f for f in python_files(*OUR_PACKAGES) if f not in skip]
    assert violations(files, banned) == []


def test_only_the_comparison_test_imports_the_comparison_example() -> None:
    files = [f for f in python_files(*OUR_PACKAGES) if f not in set(COMPARISON)]
    assert violations(files, ("examples.raw_loop_vs_prebuilt",)) == []
    assert all(f.is_file() for f in COMPARISON)


@pytest.mark.parametrize(
    ("source", "banned", "hit"),
    [
        ("import studio.graph\n", ("studio",), True),
        ("from examples.agent_demo import main\n", APP_PACKAGES, True),
        ("import examples\n", APP_PACKAGES, True),
        ("from serve import api\n", ("serve",), True),
        ("from langchain_core.messages import AIMessage\n", ("langchain_core",), True),
        ("from langgraph.prebuilt import ToolNode\n", ("langgraph.prebuilt",), True),
        ("from langgraph.graph import StateGraph\n", ("langgraph.prebuilt",), False),
        ("import studious\n", ("studio",), False),
        ("from . import studio\n", ("studio",), False),  # relative import inside a package
    ],
)
def test_scanner_detects(tmp_path: Path, source: str, banned: tuple[str, ...], hit: bool) -> None:
    probe = tmp_path / "probe.py"
    probe.write_text(source)
    assert bool(banned_imports(probe, banned)) is hit


def test_pytest_timeout_is_configured(pytestconfig: pytest.Config) -> None:
    """A hanging test must fail, not block CI (pytest-timeout, default from pyproject)."""
    assert pytestconfig.pluginmanager.hasplugin("timeout")
    assert float(pytestconfig.getini("timeout")) == 60


def test_examples_package_is_scanned() -> None:
    assert any(f.name == "agent_demo.py" for f in python_files("examples"))
