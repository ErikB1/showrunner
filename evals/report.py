"""Eval reports: one Markdown file (stamp + tables) and one JSON file (stamp, summary,
per-case results) per eval run, written side by side under ``evals/reports/``.

Every report is stamped with what is needed to read its numbers: the dataset and its
version, the model(s), prompt versions, the date, and the denominators (each table says
what its rates are out of).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "REPORTS_DIR",
    "ROOT",
    "EvalReport",
    "Table",
    "render_markdown",
    "slug",
    "source_hash",
    "write_report",
]

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
ROOT = Path(__file__).resolve().parents[1]
"""The repository root (source-hash patterns are relative to it)."""


def source_hash(patterns: Sequence[str], root: Path = ROOT) -> str:
    """A short identity of the code an eval exercised, for the report stamp:
    ``"sha256:<12 hex> over <patterns>"``, the sha256 of every file matching the glob
    ``patterns`` under ``root`` (its relative path and bytes, in path order). Any change
    to one of those files changes it."""
    files = sorted({p for pattern in patterns for p in root.glob(pattern) if p.is_file()})
    if not files:
        raise ValueError(f"no files match {list(patterns)} under {root}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return f"sha256:{digest.hexdigest()[:12]} over {', '.join(patterns)}"


@dataclass(frozen=True)
class Table:
    title: str
    columns: list[str]
    rows: list[list[str]]
    note: str | None = None
    """Shown under the title: what the rates are out of, how a column is defined."""


@dataclass
class EvalReport:
    eval: str
    """Short name (``interview``, ``retrieval``): the file name prefix."""
    title: str
    subject: str
    """What was evaluated, for the file name (e.g. ``ollama/qwen3:8b``)."""
    stamp: dict[str, Any]
    """Dataset, version, model, prompt versions, date, ...: shown as a list."""
    tables: list[Table]
    summary: dict[str, Any]
    """Machine-readable aggregates (the JSON file)."""
    cases: list[dict[str, Any]]
    """Per-case results (the JSON file)."""
    notes: list[str] = field(default_factory=list)


def slug(text: str) -> str:
    """A file-name-safe form of ``text``."""
    return re.sub(r"[^a-z0-9.]+", "-", text.lower()).strip("-.") or "unnamed"


def _cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: EvalReport) -> str:
    lines = [f"# {report.title}", ""]
    for key, value in report.stamp.items():
        shown = ", ".join(map(str, value)) if isinstance(value, list | tuple) else str(value)
        lines.append(f"- **{key}**: {shown}")
    lines.append("")
    for table in report.tables:
        lines += [f"## {table.title}", ""]
        if table.note:
            lines += [table.note, ""]
        lines.append("| " + " | ".join(_cell(c) for c in table.columns) + " |")
        lines.append("|" + "|".join("---" for _ in table.columns) + "|")
        lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in table.rows]
        lines.append("")
    if report.notes:
        lines += ["## Notes", ""]
        lines += [f"- {note}" for note in report.notes]
        lines.append("")
    return "\n".join(lines)


def write_report(report: EvalReport, out_dir: Path = REPORTS_DIR) -> tuple[Path, Path]:
    """Write ``<eval>-<subject>-<date>.md`` and ``.json`` into ``out_dir``; returns both
    paths. A rerun on the same day with the same subject replaces them."""
    out_dir.mkdir(parents=True, exist_ok=True)
    date = str(report.stamp.get("date", "undated"))[:10]
    stem = f"{report.eval}-{slug(report.subject)}-{date}"
    md, js = out_dir / f"{stem}.md", out_dir / f"{stem}.json"
    md.write_text(render_markdown(report), encoding="utf-8")
    payload = {
        "eval": report.eval,
        "stamp": report.stamp,
        "summary": report.summary,
        "cases": report.cases,
        "notes": report.notes,
    }
    js.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    return md, js
