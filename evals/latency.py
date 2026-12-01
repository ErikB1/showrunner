"""Cost and latency per finished short, from the run folders that exist.

A run folder is what ``showrunner run`` leaves under ``runs/`` (``events/<run_id>.jsonl``,
``ledger/<run_id>.jsonl``, ``videos/<run_id>/pass-1/<run_id>.mp4``). A run counts as a
**finished short** when its first pass has its mp4. :func:`find_runs` walks the given
directories for such folders (skipping virtual environments); ``python -m evals.run
latency --runs DIR [DIR ...]`` writes the report.

What is measured (first pass only: a later ``showrunner keyframes`` pass, whose events
and ledger lines carry pass 2+, is cut off), from the event log's timestamps:

==============  ===========================================================================
stage time      ``interview``: the sum of its agent invocations (``run_started`` →
                ``run_finished``), so the human's answer time between questions is left
                out; every other stage: its first event to its last
research         the gap between the interview's last event and the plot's first (fixed
                mode emits no events; agent mode's events fall inside that gap, so the
                gap is the stage's time in both modes)
human waits     the interview's answer time and the gaps at the script and storyboard
                approvals (script → storyboard, storyboard → keyframes): reported apart
machine time    the sum of the stage times and research (no human waits)
wall time       the first event to the last of pass 1 (with the human waits)
cost            the ledger's dollars for pass 1 (LLM calls and media jobs)
tokens          the ledger's LLM tokens for pass 1, per stage (the entries' ``stage``
                label): input (uncached + cache reads + cache writes) and output
                (reasoning included)
projection      what those token counts would cost at the prices of the hosted chat
                models in the price table (``kit/llm/prices.yaml``), call by call at the
                standard tier, no caching. A projection from this machine's local model,
                **not a measurement**: no hosted model ran, a hosted model tokenizes
                differently and would write other lengths and need other numbers of calls,
                and media is left out (the table has no hosted media prices)
==============  ===========================================================================

Limits, stated in the report: a revise at a gate puts the human's time at that revise
inside the script or storyboard stage time (the logs before 2026-11-27 do not mark gate
decisions); runs on the offline test model (fictional prices, fake media) are listed and
left out of the numbers; p95 of a handful of runs is the largest value or close to it.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from evals.report import ROOT, EvalReport, Table, source_hash
from kit.llm.ledger import JsonlSink, LedgerEntry, TokenCounts
from kit.llm.pricing import PriceTable, default_price_table
from kit.llm.types import Usage
from kit.runtime import Event, RunFinished, RunStarted, read_events_jsonl

__all__ = [
    "ARCHIVE_DIR",
    "PIPELINE_STAGES",
    "HostedPrice",
    "RunFolder",
    "RunTiming",
    "StageTokens",
    "find_runs",
    "hosted_chat_models",
    "latency_report",
    "percentile",
    "project_dollars",
    "report_subject",
    "shown_path",
    "time_run",
]

PIPELINE_STAGES = (
    "interview",
    "research",
    "plot",
    "script",
    "storyboard",
    "keyframes",
    "audio",
    "clips",
    "assemble",
)
OFFLINE_PROVIDERS = frozenset({"offline", "scripted"})
_LATER_PASS = re.compile(r":p(\d+)(?::|$)")
FINISHED_MARKER = "finished.json"
ARCHIVE_DIR = Path(__file__).resolve().parent / "datasets" / "finished-runs"
"""Copies of the event logs and ledgers of the finished shorts the committed latency
report counts (:func:`archive_runs`), so its numbers can be recomputed after the build's
scratch folders are gone."""
_SKIP_DIRS = frozenset({"venv", ".venv", "site-packages", "node_modules", ".git", "__pycache__"})


def percentile[T: (float, Decimal)](values: Sequence[T], q: float) -> T | None:
    """The ``q``-th percentile (0-100) by nearest rank (a value that occurred); None for
    no values. With fewer than 20 values p95 is the largest."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


@dataclass(frozen=True)
class RunFolder:
    run_id: str
    root: Path
    """The ``runs/`` directory holding the run's files."""

    @property
    def events_path(self) -> Path:
        return self.root / "events" / f"{self.run_id}.jsonl"

    @property
    def ledger_path(self) -> Path:
        return self.root / "ledger" / f"{self.run_id}.jsonl"

    @property
    def video_path(self) -> Path:
        return self.root / "videos" / self.run_id / "pass-1" / f"{self.run_id}.mp4"

    @property
    def marker_path(self) -> Path:
        """Written by :func:`archive_runs` in place of the mp4 (the video is not copied)."""
        return self.video_path.with_name(FINISHED_MARKER)

    @property
    def finished(self) -> bool:
        return self.video_path.is_file() or self.marker_path.is_file()


def find_runs(directories: Iterable[Path]) -> list[RunFolder]:
    """Every run (an event log with a ledger beside it) under ``directories``, finished
    or not, without descending into virtual environments; sorted by path."""
    found: dict[Path, RunFolder] = {}
    for top in directories:
        for here, dirs, _files in os.walk(top):
            dirs[:] = sorted(d for d in dirs if d not in _SKIP_DIRS)
            path = Path(here)
            if path.name != "events":
                continue
            for log in sorted(path.glob("*.jsonl")):
                folder = RunFolder(log.stem, path.parent)
                if folder.ledger_path.is_file():
                    found[log.resolve()] = folder
            dirs[:] = []
    return sorted(found.values(), key=lambda f: (str(f.root), f.run_id))


def archive_runs(
    folders: Iterable[RunFolder], dest: Path, *, label: Callable[[RunFolder], str]
) -> list[RunFolder]:
    """Copy each finished run's event log and ledger to ``dest/<label>/runs/`` and write
    ``videos/<run_id>/pass-1/finished.json`` (the source folder and the video's size) in
    place of the mp4; returns the copies (as :class:`RunFolder`)."""
    copies = []
    for f in folders:
        if not f.finished:
            continue
        root = dest / label(f) / "runs"
        copy = RunFolder(f.run_id, root)
        for src, dst in ((f.events_path, copy.events_path), (f.ledger_path, copy.ledger_path)):
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        copy.marker_path.parent.mkdir(parents=True, exist_ok=True)
        size = f.video_path.stat().st_size if f.video_path.is_file() else None
        marker = {"run_id": f.run_id, "source": str(f.root), "video_bytes": size}
        copy.marker_path.write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
        copies.append(copy)
    return copies


def _later_pass(e: Event) -> bool:
    match = _LATER_PASS.search(e.invocation_id)
    return match is not None and int(match.group(1)) >= 2


def _entry_pass(e: LedgerEntry) -> int:
    for key in ("keyframes_pass", "media_pass"):
        value = e.labels.get(key)
        if value and value.isdigit():
            return int(value)
    return 1


@dataclass(frozen=True)
class StageTokens:
    """LLM calls and tokens of one stage of one run (pass 1)."""

    calls: int = 0
    input: int = 0
    """Every input token: uncached, cache reads and cache writes."""
    output: int = 0
    """Output tokens, reasoning included."""
    cache_read: int = 0
    """The part of ``input`` the provider reported as read from its prompt cache."""

    def __add__(self, other: StageTokens) -> StageTokens:
        return StageTokens(
            self.calls + other.calls,
            self.input + other.input,
            self.output + other.output,
            self.cache_read + other.cache_read,
        )


def _input_tokens(t: TokenCounts) -> int:
    return t.input + t.cache_read + t.cache_write + t.cache_write_long


@dataclass
class RunTiming:
    run_id: str
    root: str
    providers: list[str]
    """LLM providers in the ledger (``provider/model``)."""
    media_models: list[str]
    stages: dict[str, float] = field(default_factory=dict)
    """Seconds per stage (see the module docstring), pass 1."""
    human_waits: dict[str, float] = field(default_factory=dict)
    machine_s: float = 0.0
    wall_s: float = 0.0
    dollars: Decimal | None = Decimal(0)
    """None when a ledger entry had no known cost."""
    llm_calls: int = 0
    media_jobs: int = 0
    cache_hits: int = 0
    tokens: dict[str, StageTokens] = field(default_factory=dict)
    """LLM calls and tokens per stage (the ledger entries' ``stage`` label), pass 1."""
    llm_usage: list[TokenCounts] = field(default_factory=list)
    """Every pass-1 LLM call's tokens, in ledger order (for :func:`project_dollars`)."""

    @property
    def total_tokens(self) -> StageTokens:
        return sum(self.tokens.values(), StageTokens())

    @property
    def offline(self) -> bool:
        return any(p.split("/")[0] in OFFLINE_PROVIDERS for p in self.providers) or any(
            m.startswith("fake") for m in self.media_models
        )


def time_run(
    events: Sequence[Event], entries: Sequence[LedgerEntry], *, run_id: str = "", root: str = ""
) -> RunTiming:
    """The timing and cost of one run's first pass (see the module docstring)."""
    cut = next((i for i, e in enumerate(events) if _later_pass(e)), len(events))
    first = list(events[:cut])
    pass1 = [e for e in entries if _entry_pass(e) == 1]
    timing = RunTiming(
        run_id=run_id,
        root=root,
        providers=sorted({f"{e.provider}/{e.model}" for e in pass1 if e.media is None}),
        media_models=sorted({e.model for e in pass1 if e.media is not None}),
    )
    by_stage: dict[str, list[Event]] = {}
    for e in first:
        by_stage.setdefault(e.stage or "", []).append(e)

    def span(stage: str) -> tuple[datetime, datetime] | None:
        evs = by_stage.get(stage)
        return (evs[0].at, evs[-1].at) if evs else None

    interview = by_stage.get("interview") or []
    starts: dict[str, datetime] = {}
    machine = 0.0
    for e in interview:
        if isinstance(e, RunStarted):
            starts[e.invocation_id] = e.at
        elif isinstance(e, RunFinished) and e.invocation_id in starts:
            machine += (e.at - starts.pop(e.invocation_id)).total_seconds()
    if interview:
        timing.stages["interview"] = machine
        whole = (interview[-1].at - interview[0].at).total_seconds()
        timing.human_waits["interview answers"] = max(0.0, whole - machine)
    for stage in PIPELINE_STAGES:
        if stage in ("interview", "research"):
            continue
        s = span(stage)
        if s is not None:
            timing.stages[stage] = (s[1] - s[0]).total_seconds()
    gaps = (
        ("research", "interview", "plot", None),
        ("script approval", "script", "storyboard", "human"),
        ("storyboard approval", "storyboard", "keyframes", "human"),
    )
    for name, before, after, kind in gaps:
        a, b = span(before), span(after)
        if a is None or b is None:
            continue
        gap = max(0.0, (b[0] - a[1]).total_seconds())
        if kind is None:
            timing.stages[name] = gap
        else:
            timing.human_waits[name] = gap
    timing.machine_s = sum(timing.stages.values())
    if first:
        timing.wall_s = (first[-1].at - first[0].at).total_seconds()
    costs = [e.cost_total for e in pass1]
    timing.dollars = None if None in costs else sum((c for c in costs if c), Decimal(0))
    timing.llm_calls = sum(1 for e in pass1 if e.media is None)
    for e in pass1:
        if e.media is not None:
            continue
        stage = e.labels.get("stage") or "(no stage)"
        add = StageTokens(1, _input_tokens(e.tokens), e.tokens.output, e.tokens.cache_read)
        timing.tokens[stage] = timing.tokens.get(stage, StageTokens()) + add
        timing.llm_usage.append(e.tokens)
    timing.media_jobs = sum(1 for e in pass1 if e.media is not None and not e.cache_hit)
    timing.cache_hits = sum(1 for e in pass1 if e.cache_hit)
    return timing


def shown_path(path: Path) -> str:
    """``path`` relative to the repository when it is inside it (reports never carry an
    absolute path of this machine), else as given."""
    resolved = path.resolve()
    return resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else str(path)


def load_timings(folders: Iterable[RunFolder]) -> list[RunTiming]:
    out = []
    for f in folders:
        events = read_events_jsonl(f.events_path)
        entries = JsonlSink(f.ledger_path, lock=False).load()
        out.append(time_run(events, entries, run_id=f.run_id, root=shown_path(f.root)))
    return out


@dataclass(frozen=True)
class HostedPrice:
    """A hosted chat model of the price table and its standard per-token prices on the
    projection's date."""

    provider: str
    model: str
    input: Decimal
    output: Decimal
    effective_from: str
    checked: str


def hosted_chat_models(table: PriceTable, at: datetime) -> list[HostedPrice]:
    """Every priced chat model (token prices) of a provider that is not free, in table
    order."""
    free = {fp.provider for fp in table.free_providers}
    out = []
    for mp in table.models:
        entry = mp.entry_on(at.astimezone(UTC).date())
        if mp.provider in free or entry is None or entry.tokens is None:
            continue
        if entry.tokens.input is None or entry.tokens.output is None:
            continue
        out.append(
            HostedPrice(
                mp.provider,
                mp.model,
                entry.tokens.input,
                entry.tokens.output,
                entry.effective_from.isoformat(),
                entry.checked.isoformat(),
            )
        )
    return out


def project_dollars(
    usage: Iterable[TokenCounts], table: PriceTable, price: HostedPrice, at: datetime
) -> Decimal:
    """What ``usage`` (one item per call) would cost on ``price``'s model, call by call at
    the standard tier with no caching (every input token at the uncached rate). A
    PROJECTION: see the module docstring."""
    total = Decimal(0)
    for t in usage:
        u = Usage(
            input_tokens=_input_tokens(t), output_tokens=t.output, reasoning_tokens=t.reasoning
        )
        total += table.cost(u, provider=price.provider, model=price.model, at=at).total
    return total


def report_subject(searched: Sequence[Path]) -> str:
    """``finished-runs`` for the committed archive (:data:`ARCHIVE_DIR`) alone, else
    ``run-folders``: a report over other folders never overwrites the committed one."""
    if [p.resolve() for p in searched] == [ARCHIVE_DIR.resolve()]:
        return "finished-runs"
    return "run-folders"


def _s(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def _n(value: float | None) -> str:
    return "-" if value is None else f"{value:,.0f}"


def _usd(value: Decimal | None) -> str:
    return "-" if value is None else f"${value:.4f}"


def _dec(value: Decimal | None) -> str | None:
    return None if value is None else str(value)


def latency_report(
    folders: Sequence[RunFolder],
    *,
    searched: Sequence[Path],
    started: datetime | None = None,
    prices: PriceTable | None = None,
) -> EvalReport:
    """The report over the finished shorts among ``folders`` (see the module docstring).
    ``prices``: the table the projection reads (default: the built-in one)."""
    started = started or datetime.now(UTC)
    table = prices or default_price_table()
    finished = [f for f in folders if f.finished]
    timings = load_timings(finished)
    counted = [t for t in timings if not t.offline]
    excluded = [t for t in timings if t.offline]
    n = len(counted)
    rows: list[list[str]] = []
    for stage in PIPELINE_STAGES:
        values = [t.stages[stage] for t in counted if stage in t.stages]
        rows.append(
            [stage, str(len(values)), _s(percentile(values, 50)), _s(percentile(values, 95))]
        )
    for name, values in (
        ("machine time (no human waits)", [t.machine_s for t in counted]),
        ("wall time (with human waits)", [t.wall_s for t in counted]),
    ):
        rows.append(
            [name, str(len(values)), _s(percentile(values, 50)), _s(percentile(values, 95))]
        )
    waits = sorted({k for t in counted for k in t.human_waits})
    wait_rows = [
        [
            k,
            str(sum(1 for t in counted if k in t.human_waits)),
            _s(percentile([t.human_waits[k] for t in counted if k in t.human_waits], 50)),
            _s(percentile([t.human_waits[k] for t in counted if k in t.human_waits], 95)),
        ]
        for k in waits
    ]
    dollars = [float(t.dollars) for t in counted if t.dollars is not None]
    cost_rows = [
        [
            "dollars per short (ledger)",
            str(len(dollars)),
            f"${percentile(dollars, 50):.4f}" if dollars else "-",
            f"${percentile(dollars, 95):.4f}" if dollars else "-",
        ]
    ]
    token_rows: list[list[str]] = []
    token_stages = [st for st in PIPELINE_STAGES if any(st in t.tokens for t in counted)]
    token_stages += sorted({st for t in counted for st in t.tokens} - set(token_stages))
    for name, per_run in [
        *((st, [t.tokens.get(st, StageTokens()) for t in counted]) for st in token_stages),
        ("whole short", [t.total_tokens for t in counted]),
    ]:
        token_rows.append(
            [
                name,
                str(len(per_run)),
                _n(percentile([x.calls for x in per_run], 50)),
                _n(percentile([x.input for x in per_run], 50)),
                _n(percentile([x.input for x in per_run], 95)),
                _n(percentile([x.output for x in per_run], 50)),
                _n(percentile([x.output for x in per_run], 95)),
                _n(sum(x.input for x in per_run)),
                _n(sum(x.cache_read for x in per_run)),
                _n(sum(x.output for x in per_run)),
            ]
        )
    hosted = hosted_chat_models(table, started)
    projected: dict[str, list[Decimal]] = {}
    projection_rows = []
    for hp in hosted:
        values = [project_dollars(t.llm_usage, table, hp, started) for t in counted]
        projected[f"{hp.provider}/{hp.model}"] = values
        projection_rows.append(
            [
                f"{hp.provider}/{hp.model}",
                f"${hp.input} / ${hp.output}",
                f"{hp.effective_from} (checked {hp.checked})",
                _usd(percentile(values, 50)),
                _usd(percentile(values, 95)),
                _usd(sum(values, Decimal(0)) if values else None),
            ]
        )
    run_rows = [
        [
            t.run_id,
            ", ".join(t.providers) or "-",
            _s(t.machine_s),
            _s(t.wall_s),
            "unknown" if t.dollars is None else f"${t.dollars:.4f}",
            str(t.llm_calls),
            f"{t.total_tokens.input:,} / {t.total_tokens.output:,}",
            str(t.media_jobs),
            t.root,
        ]
        for t in counted
    ]
    tables = [
        Table(
            "Seconds per stage, per finished short (first pass)",
            ["stage", "runs", "p50 s", "p95 s"],
            rows,
            note=(
                f"Denominator: {n} finished shorts on real models ({len(excluded)} offline "
                "test-model runs left out). Stage times leave out the human's waits (below); "
                "p95 is by nearest rank, so with fewer than 20 runs it is the slowest run."
            ),
        ),
        Table(
            "Human waits (not in the machine time)",
            ["wait", "runs", "p50 s", "p95 s"],
            wait_rows or [["(none)", "0", "-", "-"]],
        ),
        Table(
            "Cost per finished short",
            ["metric", "runs", "p50", "p95"],
            cost_rows,
            note="The ledger's dollars for the first pass: LLM calls and media jobs.",
        ),
        Table(
            "LLM tokens per stage, per finished short (first pass)",
            [
                "stage",
                "runs",
                "calls p50",
                "input p50",
                "input p95",
                "output p50",
                "output p95",
                "input, all runs",
                "of which cache read",
                "output, all runs",
            ],
            token_rows,
            note=(
                "From the ledger: every pass-1 LLM call, by the stage label it carries. Input "
                "counts every prompt token: uncached plus what Ollama reported as read from its "
                "prompt cache (shown apart); output includes reasoning. These are the local "
                "model's (qwen3:8b on "
                "Ollama) token counts, by its own tokenizer. Percentiles by nearest rank, of "
                f"{n} runs; a stage's p50 and the whole short's p50 can come from different "
                "runs, so the stage rows do not add up to the whole-short row."
            ),
        ),
        Table(
            "PROJECTION, not a measurement: these token counts at hosted prices",
            [
                "model",
                "$ per 1M input / output",
                "price effective from",
                "LLM $ per short p50",
                "LLM $ per short p95",
                f"LLM $, all {n} runs",
            ],
            projection_rows or [["(no hosted chat model priced)", "-", "-", "-", "-", "-"]],
            note=(
                "What the LLM calls of these runs would cost if each call, with the same input "
                "and output token counts, had been billed by a hosted chat model of "
                "kit/llm/prices.yaml (standard tier, prices in effect on the report date; "
                "every input token at the uncached rate, the cache reads Ollama reported "
                "included, since a hosted cache would need its own hints and would hit "
                "differently). No hosted model ran: a hosted model tokenizes differently, "
                "writes answers of other lengths and would need other numbers of calls "
                "(interview questions, writer/critic rounds, continuity rounds, repairs), so "
                "the real cost can be well above or below this. Media is left out: the price "
                "table has no hosted image, video, speech or music prices (every media job "
                "here ran locally at $0)."
            ),
        ),
        Table(
            "Runs counted",
            [
                "run",
                "LLM",
                "machine s",
                "wall s",
                "dollars",
                "LLM calls",
                "LLM tokens in / out",
                "media jobs",
                "folder",
            ],
            run_rows or [["(none)", "-", "-", "-", "-", "-", "-", "-", "-"]],
        ),
    ]
    notes = [
        "Times start at the run's first event (the first interview call) and end at its "
        "last (the assembly), so process start-up before the first model call (loading "
        "the retriever and the corpus index; about 10 s on one run timed by the clock) "
        "is not counted; the model loads that happen between stages are.",
        "A revise at a gate puts the human's time at that revise inside the script or "
        "storyboard stage time (logs before 2026-11-27 do not mark gate decisions).",
        *(
            f"Left out (offline test model, fictional prices): {t.run_id} in {t.root}"
            for t in excluded
        ),
        *(
            f"Not finished (no pass-1 mp4): {f.run_id} in {shown_path(f.root)}"
            for f in folders
            if not f.finished
        ),
    ]
    summary: dict[str, Any] = {
        "finished_real": n,
        "finished_offline": len(excluded),
        "unfinished": len(folders) - len(finished),
        "stages": {
            s: {
                "runs": len(v := [t.stages[s] for t in counted if s in t.stages]),
                "p50": percentile(v, 50),
                "p95": percentile(v, 95),
            }
            for s in PIPELINE_STAGES
        },
        "machine_p50": percentile([t.machine_s for t in counted], 50),
        "machine_p95": percentile([t.machine_s for t in counted], 95),
        "dollars_p50": percentile(dollars, 50),
        "dollars_p95": percentile(dollars, 95),
        "tokens_per_short": {
            "input_p50": percentile([t.total_tokens.input for t in counted], 50),
            "input_p95": percentile([t.total_tokens.input for t in counted], 95),
            "output_p50": percentile([t.total_tokens.output for t in counted], 50),
            "output_p95": percentile([t.total_tokens.output for t in counted], 95),
            "input_all": sum(t.total_tokens.input for t in counted),
            "cache_read_all": sum(t.total_tokens.cache_read for t in counted),
            "output_all": sum(t.total_tokens.output for t in counted),
        },
        "projection_not_measured": {
            model: {
                "p50": _dec(percentile(values, 50)),
                "p95": _dec(percentile(values, 95)),
                "all_runs": _dec(sum(values, Decimal(0))),
            }
            for model, values in projected.items()
        },
    }
    return EvalReport(
        eval="latency",
        title="Cost and latency per finished short",
        subject=report_subject(searched),
        stamp={
            "date": started.strftime("%Y-%m-%d %H:%M UTC"),
            "runs searched": [shown_path(p) for p in searched],
            "finished shorts": f"{n} on real models, {len(excluded)} offline (left out)",
            "code": source_hash(["evals/latency.py"]),
        },
        tables=tables,
        summary=summary,
        cases=[_case(t) for t in timings],
        notes=notes,
    )


def _case(t: RunTiming) -> dict[str, Any]:
    return {
        "run_id": t.run_id,
        "root": t.root,
        "providers": t.providers,
        "media_models": t.media_models,
        "offline": t.offline,
        "stages": t.stages,
        "human_waits": t.human_waits,
        "machine_s": t.machine_s,
        "wall_s": t.wall_s,
        "dollars": None if t.dollars is None else str(t.dollars),
        "llm_calls": t.llm_calls,
        "media_jobs": t.media_jobs,
        "cache_hits": t.cache_hits,
        "tokens": {st: asdict(x) for st, x in t.tokens.items()},
    }


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m evals.latency archive DEST DIR [DIR ...]``: copy the finished shorts
    on real models found under the DIRs into DEST (see :func:`archive_runs`)."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 3 or args[0] != "archive":
        print("usage: python -m evals.latency archive DEST DIR [DIR ...]", file=sys.stderr)
        return 2
    dest, dirs = Path(args[1]), [Path(a) for a in args[2:]]
    found = [f for f in find_runs(dirs) if f.finished]
    real = {t.run_id for t in load_timings(found) if not t.offline}
    keep = [f for f in found if f.run_id in real]

    def label(f: RunFolder) -> str:
        parent = f.root.parent
        if parent.resolve() == ROOT:
            return "repo"
        return re.sub(r"[^A-Za-z0-9.-]+", "-", f"{parent.parent.name}-{parent.name}").strip("-")

    for copy in archive_runs(keep, dest, label=label):
        print(f"archived {copy.run_id} -> {copy.root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
