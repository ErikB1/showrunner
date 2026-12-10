"""The results table: one Markdown file and one JSON file with every number the evals have.

Three parts (:func:`render_results`):

1. **This run**: the metrics of the stage suite (:mod:`evals.suite`), one row each, the
   value with its denominator (``k/n (p%)``), which direction is better and whether the CI
   gate (:mod:`evals.gate`) checks it; stamped with the mode (replayed from cassettes,
   recorded or live), the model, the dataset and subset versions, the prompt versions and
   the code hash. Nothing in it depends on the clock or on timing, so two replays of the
   same cassettes write byte-identical files.
2. **Committed reports**: the latest committed report (``evals/reports/<eval>-*.json`` and
   its ``.md``) of each eval this command does not run (they need the GPU, the embedding
   models and Postgres, or hand labels), with its headline rows, its file and its date
   (:func:`gather_reports`). An eval with no committed report yet has a row saying so.
3. **Not done yet** (:data:`PENDING`): numbers that need what this machine does not have
   (hand labels, hosted API keys), listed so they are not silently missing.

Metric values are counts with their denominator (:class:`Metric`), never a bare rate:
the gate compares the rates and states its tolerance in cases.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

from evals.report import REPORTS_DIR, ROOT

__all__ = [
    "GATHERED",
    "PENDING",
    "Gathered",
    "Metric",
    "Pending",
    "SuiteResults",
    "Z",
    "can_fail",
    "gate_status",
    "gather_reports",
    "load_results",
    "render_results",
    "tolerance",
    "write_results",
]


@dataclass(frozen=True)
class Metric:
    """One number of the results table: ``numerator`` out of ``denominator``."""

    eval: str
    name: str
    """Stable id (``script.round1_code_pass``): the baseline is keyed by it."""
    label: str
    numerator: int
    denominator: int
    higher_is_better: bool = True
    gated: bool = True
    """Checked by the CI gate (else shown only)."""
    fixed_denominator: bool = True
    """The denominator is fixed by the subset (cases); otherwise it is itself an outcome
    (rounds, scripts reaching the critic) and may move between recordings."""

    @property
    def rate(self) -> float | None:
        return self.numerator / self.denominator if self.denominator else None

    def shown(self) -> str:
        if not self.denominator:
            return f"{self.numerator}/0"
        return (
            f"{self.numerator}/{self.denominator} ({100 * self.numerator / self.denominator:.0f}%)"
        )


Z = 2.0
"""Standard deviations of the CI gate's tolerance (:func:`tolerance`, :mod:`evals.gate`)."""
_EPS = 1e-9


def tolerance(numerator: int, denominator: int, z: float = Z) -> int:
    """The gate's allowed change in cases for ``numerator`` of ``denominator``:
    ``ceil(z * sqrt(2 * n * p * (1 - p)))``, ``p = (k + 1) / (n + 2)`` (see :mod:`evals.gate`)."""
    if denominator <= 0:
        return 0
    p = (numerator + 1) / (denominator + 2)
    return math.ceil(z * math.sqrt(2 * denominator * p * (1 - p)) - _EPS)


def can_fail(metric: Metric, z: float = Z) -> bool:
    """Whether the gate could fail ``metric`` at all: its worst possible value (0/n when
    higher is better, n/n when lower is) is further from it than the tolerance. A metric
    near the bad end of a small denominator cannot (e.g. 1/4 with a tolerance of 3)."""
    if metric.denominator <= 0:
        return False
    worst = metric.numerator if metric.higher_is_better else metric.denominator - metric.numerator
    return worst > tolerance(metric.numerator, metric.denominator, z)


def gate_status(metric: Metric, z: float = Z) -> str:
    """The results table's "gated" cell: ``yes``, ``no`` (shown only, by design) or why
    a metric meant for the gate is not checked at this size."""
    if not metric.gated:
        return "no"
    if can_fail(metric, z):
        return "yes"
    tol = tolerance(metric.numerator, metric.denominator, z)
    return f"no: cannot fail at this size (tolerance {tol} of {metric.denominator})"


@dataclass(frozen=True)
class Gathered:
    """An eval this command does not run, from its latest committed report."""

    eval: str
    why: str
    """Why it is not run here (what it needs)."""
    report: str | None = None
    """The report's Markdown file, relative to the repository root (None: no report)."""
    date: str | None = None
    title: str | None = None
    rows: list[list[str]] = field(default_factory=list)
    """Headline rows ``[metric, value]``: from the report's JSON summary for the evals in
    :data:`HEADLINE_SUMMARIES`, else its first table (or the section :data:`HEADLINE_TABLES`
    names)."""


@dataclass(frozen=True)
class Pending:
    what: str
    waiting_for: str


GATHERED: tuple[tuple[str, str], ...] = (
    ("retrieval", "needs the embedding and rerank models and the Postgres index"),
    ("keyframes", "needs the GPU (image model and scorers)"),
    ("scoring", "needs the GPU (scorer validation)"),
    ("judges", "needs only the hand labels (runs on the CPU, about 2 minutes)"),
    ("vlm-judge", "needs the GPU (the VLM)"),
    ("security", "run separately (injection suite)"),
    (
        "matrix",
        "needs the hosted providers' API keys (it spends money on them), Ollama, Postgres "
        "and the ml extra",
    ),
    ("pairwise", "needs the GPU (the VLM)"),
    (
        "latency",
        "needs finished pipeline runs (GPU, Ollama); recomputed from their committed "
        "event logs and ledgers by `python -m evals.run latency`",
    ),
)
"""Evals whose latest committed report the table gathers, with why they are not run by
``showrunner eval --suite stage``."""

PENDING: tuple[Pending, ...] = (
    Pending(
        "Judge calibration: Cohen's kappa of the VLM judge and the learned judge against "
        "human labels (~150-200 keyframes/shots), with the order-swap bias check",
        "a hand-labelling session",
    ),
    Pending(
        "This suite on a hosted cheap model (the CI tag job, `--live`)",
        "an API key as a GitHub secret (the tag-only job has never run)",
    ),
)


@dataclass
class SuiteResults:
    """What the stage suite produced: the stamp and the metrics."""

    suite: str
    tier: str
    stamp: dict[str, Any]
    """Mode, model, dataset, subset, prompts, code, cassettes: shown as a list."""
    metrics: list[Metric]
    calls: list[list[str]] = field(default_factory=list)
    """Rows ``[eval, provider calls, tokens in / out, dollars]`` (deterministic in replay)."""
    gathered: list[Gathered] = field(default_factory=list)
    pending: list[Pending] = field(default_factory=lambda: list(PENDING))

    def to_json(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "tier": self.tier,
            "stamp": self.stamp,
            "metrics": [asdict(m) for m in self.metrics],
            "calls": self.calls,
            "gathered": [asdict(g) for g in self.gathered],
            "pending": [asdict(p) for p in self.pending],
        }


def load_results(path: Path) -> SuiteResults:
    data = json.loads(path.read_text(encoding="utf-8"))
    return SuiteResults(
        suite=data["suite"],
        tier=data["tier"],
        stamp=data["stamp"],
        metrics=[Metric(**m) for m in data["metrics"]],
        calls=data.get("calls", []),
        gathered=[Gathered(**g) for g in data.get("gathered", [])],
        pending=[Pending(**p) for p in data.get("pending", [])],
    )


# =========================================================================== gathering

_DATED = re.compile(r"-(\d{4}-\d{2}-\d{2})$")
MAX_GATHERED_ROWS = 10


HEADLINE_TABLES: dict[str, str] = {"scoring": "Alignment (SigLIP 2"}
"""Evals whose headline is not their report's first table: the start of the title of the
section to take instead (the scorer validation's first table is generation timings)."""


def _of(pair: Sequence[int]) -> str:
    k, n = pair
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else f"{k}/0"


def _vlm_judge_rows(summary: dict[str, Any]) -> list[list[str]]:
    """The VLM judge's outcome: coverage, the discrimination verdict per question, the
    order-swap flips, parse failures, and the calibration against the hand labels
    (waiting until they exist)."""
    flagged = set(summary.get("non_discriminating") or [])
    rows = [["items judged", _of([summary["items"], summary["label_set_items"]])]]
    for question, pair in summary["yes_share"].items():
        verdict = " (NOT DISCRIMINATING)" if question in flagged else ""
        rows.append([f"'{question}' answered yes, of the calls", _of(pair) + verdict])
    swap = summary["order_swap"]["identity"]
    rows.append(["identity order-swap flips", _of([swap["flips"], swap["both_parsed"]])])
    bad = [summary["unparseable"][q] for q in summary["unparseable"]]
    rows.append(["unparseable answers", _of([sum(b[0] for b in bad), sum(b[1] for b in bad)])])
    rows.append(
        [
            "Cohen's kappa against the hand labels",
            "measured (see the report)"
            if summary.get("hand_labels")
            else "waiting for the hand labels",
        ]
    )
    return rows


def _pairwise_rows(summary: dict[str, Any]) -> list[list[str]]:
    """The pairwise outcome: what was compared, the position test, and whether
    Bradley-Terry could tell the versions apart."""
    bt = summary["bradley_terry"]
    swap = summary["order_swap"]
    strengths = bt["regularised"]["rel"]
    spread = max(strengths.values()) - min(strengths.values())
    if summary.get("position_driven"):
        verdict = "could not tell the versions apart (position-driven)"
    elif spread == 0:
        verdict = "could not tell the versions apart"
    else:
        verdict = "strengths: " + ", ".join(f"{v} {x:+.2f}" for v, x in strengths.items())
    return [
        ["comparisons (distinct image pairs)", f"{bt['comparisons']} ({swap['pairs']})"],
        ["first position picked, of the parsed calls", _of([swap["first_picked"], swap["parsed"]])],
        ["order-swap flips, of the pairs", _of([swap["flips"], swap["both_parsed"]])],
        ["Bradley-Terry", verdict],
    ]


def _latency_rows(summary: dict[str, Any]) -> list[list[str]]:
    """Cost and latency per finished short: the run count, machine time, the slowest
    stage, the ledger's dollars and the LLM tokens per short (the report's projection to
    hosted prices is not a result and is left out)."""
    n = summary["finished_real"]
    stage = summary["stages"]["keyframes"]
    tokens = summary["tokens_per_short"]
    return [
        ["finished shorts on real models (local)", str(n)],
        [
            "machine seconds per short, p50 / p95 (p95 = the slowest run)",
            f"{summary['machine_p50']:.1f} / {summary['machine_p95']:.1f}",
        ],
        ["keyframes stage seconds, p50 / p95", f"{stage['p50']:.1f} / {stage['p95']:.1f}"],
        [
            "dollars per short (ledger), p50 / p95",
            f"${summary['dollars_p50']:.4f} / ${summary['dollars_p95']:.4f} (all models local)",
        ],
        [
            "LLM tokens per short, p50 in / out",
            f"{tokens['input_p50']:,} / {tokens['output_p50']:,}",
        ],
    ]


_MATRIX_QUALITY = {"interview": 1, "script": 2, "storyboard": 1}
"""How many of each stage's leading quality entries the matrix headline shows (the
script's: code checks of the offered scripts, then the scripts offered of the cases)."""


def _matrix_rows(summary: dict[str, Any]) -> list[list[str]]:
    """One row per provider: its status; on a row that ran, the headline quality of each
    stage, each with its own name and denominator; the cases that ended in an error and
    the ledger's dollars."""
    rows = []
    for name, row in summary["providers"].items():
        parts = [f"status {row['status']}"]
        stages = row["stages"]
        if stages:
            if row["status"] == "ran":
                for stage, shown in _MATRIX_QUALITY.items():
                    s = stages.get(stage)
                    if s is None:
                        continue
                    if s["error"] is not None:
                        parts.append(f"{stage}: failed")
                        continue
                    quality = ", ".join(f"{m} {_of([k, n])}" for m, k, n in s["quality"][:shown])
                    parts.append(f"{stage}: {quality}")
            errors = sum(len(s["case_errors"]) for s in stages.values())
            dollars = row["dollars"]
            parts.append(f"cases ended in an error {errors}")
            parts.append(
                "dollars unknown" if dollars is None else f"dollars ${Decimal(dollars):.4f}"
            )
        rows.append([name, "; ".join(parts)])
    return rows


HEADLINE_SUMMARIES: dict[str, Callable[[dict[str, Any]], list[list[str]]]] = {
    "vlm-judge": _vlm_judge_rows,
    "pairwise": _pairwise_rows,
    "latency": _latency_rows,
    "matrix": _matrix_rows,
}
"""Evals whose headline is their outcome, built from the report's JSON summary (no
numbers written here); if the summary lacks a key, the report's table is used instead."""


def _first_table(markdown: str, section: str | None = None) -> list[list[str]]:
    """The rows of the first table in one of our reports (:func:`evals.report.render_markdown`),
    as ``[metric, value]``: a two-column table as is; a wider one as ``[first cell,
    "column value; ..."]``."""
    lines = markdown.splitlines()
    begin = 0
    if section is not None:
        begin = next((i for i, line in enumerate(lines) if line.startswith(f"## {section}")), -1)
        if begin < 0:
            return []
    start = next((i for i, line in enumerate(lines) if i >= begin and line.startswith("| ")), None)
    if start is None:
        return []
    table = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        table.append([c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", line)[1:-1]])
    if len(table) < 3:
        return []
    header, body = table[0], table[2:]
    if len(header) == 2:
        return [row[:2] for row in body]
    return [
        [row[0], "; ".join(f"{h} {v}" for h, v in zip(header[1:], row[1:], strict=False))]
        for row in body
    ]


def gather_reports(
    evals: Sequence[tuple[str, str]] = GATHERED, reports_dir: Path = REPORTS_DIR
) -> list[Gathered]:
    """The latest committed report of each eval: of the files ``<eval>-<subject>-<date>.json``
    (variants with a suffix after the date, e.g. ``-before-fix``, are earlier runs kept for
    comparison and are skipped), the one with the latest stamped date."""
    out = []
    for name, why in evals:
        candidates = []
        for js in sorted(reports_dir.glob(f"{name}-*.json")):
            dated = _DATED.search(js.stem)
            if dated is None:
                continue
            try:
                data = json.loads(js.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if data.get("eval") != name:
                continue
            date = str((data.get("stamp") or {}).get("date") or dated[1])
            candidates.append((date, js, data))
        if not candidates:
            out.append(Gathered(eval=name, why=why))
            continue
        date, js, data = max(candidates, key=lambda c: (c[0], c[1]))
        md = js.with_suffix(".md")
        text = md.read_text(encoding="utf-8") if md.exists() else ""
        title = text.splitlines()[0].removeprefix("# ").strip() if text else None
        shown = md if md.exists() else js
        path = shown.resolve()
        rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
        out.append(
            Gathered(
                eval=name,
                why=why,
                report=rel,
                date=date,
                title=title,
                rows=_headline(name, data, text)[:MAX_GATHERED_ROWS],
            )
        )
    return out


def _headline(name: str, data: dict[str, Any], markdown: str) -> list[list[str]]:
    build = HEADLINE_SUMMARIES.get(name)
    if build is not None:
        try:
            return build(data.get("summary") or {})
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            pass  # another shape of summary: fall back to the report's own table
    return _first_table(markdown, HEADLINE_TABLES.get(name))


# =========================================================================== rendering


def _cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def _table(columns: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(_cell(c) for c in columns) + " |"]
    lines.append("|" + "|".join("---" for _ in columns) + "|")
    lines += ["| " + " | ".join(_cell(str(c)) for c in row) + " |" for row in rows]
    return [*lines, ""]


def render_results(results: SuiteResults) -> str:
    lines = [f"# Results: {results.suite} evals, {results.tier} tier", ""]
    for key, value in results.stamp.items():
        shown = ", ".join(map(str, value)) if isinstance(value, list | tuple) else str(value)
        lines.append(f"- **{key}**: {shown}")
    lines += ["", "## This run", ""]
    lines.append(
        "One row per metric: the value out of its denominator. gated: checked by the CI gate "
        "(`showrunner gate`, baseline `evals/baseline/stage-cheap.json`); the others are "
        "shown only (uncalibrated critic scores, metrics true by construction, and metrics "
        "whose worst possible value is within their tolerance at this sample size, which the "
        "gate could never fail). Model-judged "
        "criteria are the script stage's own critic judging its own writer, on the same "
        "model, not calibrated against human labels."
    )
    lines.append("")
    lines += _table(
        ["eval", "metric", "value", "better", "gated", "id"],
        [
            [
                m.eval,
                m.label,
                m.shown(),
                "higher" if m.higher_is_better else "lower",
                gate_status(m),
                f"`{m.name}`",
            ]
            for m in results.metrics
        ],
    )
    if results.calls:
        lines += ["## Calls and cost of this run", ""]
        lines.append(
            "From the ledger. In a replay the calls are answered by the cassettes: these are "
            "the recorded calls' numbers, and nothing was paid or sent anywhere."
        )
        lines.append("")
        lines += _table(["eval", "provider calls", "tokens in / out", "dollars"], results.calls)
    lines += ["## Committed reports (not run by this command)", ""]
    lines.append(
        "The latest committed report of each eval this command does not run, with where it "
        "came from and its date; its headline rows as the report states them."
    )
    lines.append("")
    rows: list[list[str]] = []
    for g in results.gathered:
        if g.report is None:
            rows.append([g.eval, "no committed report yet", "-", "-", g.why])
            continue
        source = f"`{g.report}`"
        if not g.rows:
            rows.append(
                [g.eval, g.title or "-", "(no summary table)", f"{source}, {g.date}", g.why]
            )
        for i, (metric, value) in enumerate(g.rows):
            rows.append(
                [
                    g.eval if i == 0 else "",
                    metric,
                    value,
                    f"{source}, {g.date}" if i == 0 else "",
                    g.why if i == 0 else "",
                ]
            )
    lines += _table(["eval", "metric", "value", "report, date", "not run here because"], rows)
    lines += ["## Not done yet", ""]
    lines.append("Numbers that cannot exist yet; listed so they are not silently missing.")
    lines.append("")
    lines += _table(
        ["what", "needs"],
        [[p.what, p.waiting_for] for p in results.pending],
    )
    return "\n".join(lines)


def write_results(results: SuiteResults, out_dir: Path) -> tuple[Path, Path]:
    """``<suite>-<tier>.md`` and ``.json`` in ``out_dir`` (no date in the name: the file is
    the table as it stands, rewritten by every run)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{results.suite}-{results.tier}"
    md, js = out_dir / f"{stem}.md", out_dir / f"{stem}.json"
    md.write_text(render_results(results), encoding="utf-8")
    js.write_text(json.dumps(results.to_json(), indent=2) + "\n", encoding="utf-8")
    return md, js
