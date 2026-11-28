"""Storyboard eval: the storyboard stage on the approved scripts of the brief dataset.

For each case of the brief dataset the stage (:class:`studio.stages.storyboard.StoryboardStage`)
runs on the ground-truth brief (:func:`evals.datasets.case_brief`) and on that case's
approved script, taken from a script eval report (``evals/reports/script-*.json``, the
scripts the script stage wrote on the same model; the file and its sha256 are in the
stamp). Taking the scripts from a stored report isolates the storyboard stage: every run
of this eval sees the same scripts, and the research / plot / script calls are not paid
again. A case whose script failed in that report is skipped and counted.

The eval approves the first storyboard offered (no revisions) and records what the stage
reports: the continuity validator's problems in every round (so the pass rate before
feedback is round 1's, after feedback the offered storyboard's), the rounds used, the
scenes sent back, shots per storyboard, the duration fit against the script, the bible
check, and from the ledger the calls, tokens, the largest prompt per call kind (the
context each call needed, against the 4,096-token window of the local model) and cost.
A stage that raises (``StoryboardError``, ``LLMError``) is recorded as a failure.

The continuity validator is deterministic code, so its pass rate is a measured number,
not a judge's opinion; what it checks is listed in :mod:`studio.stages.storyboard`. It does
not judge whether the shots are good shots.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from evals.datasets import BriefCase, BriefDataset, case_brief
from evals.metrics import mean
from evals.report import REPORTS_DIR, ROOT, EvalReport, Table, source_hash
from evals.script import _interview_json, _pct
from kit.llm.adapters.base import ChatModel
from kit.llm.errors import LLMError
from kit.llm.ledger import Ledger
from kit.llm.types import Effort, Usage
from kit.runtime import new_id
from studio.schemas import Script
from studio.stages.script import ScriptResult, duration_bounds
from studio.stages.storyboard import (
    BIBLE_PROMPT,
    SHOTS_PROMPT,
    StoryboardError,
    StoryboardResult,
    StoryboardStage,
    pending_storyboard_approval,
)

__all__ = [
    "DEFAULT_SCRIPTS",
    "PROBLEM_KINDS",
    "STAGE_CODE",
    "StoryboardRun",
    "load_scripts",
    "problem_kind",
    "run_storyboard_case",
    "run_storyboard_eval",
]

STAGE_CODE = ("studio/stages/*.py", "studio/schemas.py", "studio/prompts/storyboard/*.j2")
DEFAULT_SCRIPTS = REPORTS_DIR / "script-ollama-qwen3-8b-2026-11-26.json"
"""The script eval report whose approved scripts are the input (``--scripts`` overrides)."""

PROBLEM_KINDS: tuple[tuple[str, str], ...] = (
    ("no shots", r"has no shots"),
    ("scene duration", r"shot durations add up"),
    ("shot length", r"lasts \d+ s; each shot"),
    ("narration split", r"narration, joined in order"),
    ("character not in bible", r"not in the character bible"),
    ("named but not listed", r"does not list them"),
    ("jump cut", r"a jump cut"),
    ("must-avoid", r"must-avoid"),
    ("text length", r"characters; at most"),
    ("duplicate id", r"used twice"),
)
"""Continuity problem kinds, recognised by their message (first match wins)."""


def problem_kind(message: str) -> str:
    return next((kind for kind, pattern in PROBLEM_KINDS if re.search(pattern, message)), "other")


def load_scripts(path: Path) -> tuple[dict[str, Script], str]:
    """The approved script of each case in a script eval report (cases without one are
    left out) and the file's sha256 (first 12 hex digits)."""
    raw = path.read_bytes()
    data = json.loads(raw)
    scripts = {
        c["id"]: Script.model_validate(c["script"]) for c in data["cases"] if c.get("script")
    }
    return scripts, hashlib.sha256(raw).hexdigest()[:12]


async def run_storyboard_case(
    case: BriefCase,
    script: Script,
    *,
    stage: StoryboardStage,
    ledger: Ledger,
    run_id: str,
) -> dict[str, Any]:
    """The stage on one case, approving the first storyboard; the per-case record."""
    brief = case_brief(case)
    # The script's citations refer to that run's passages, which this eval does not have.
    bare = Script.model_validate(
        {
            **script.model_dump(),
            "scenes": [{**s.model_dump(), "citations": []} for s in script.scenes],
        }
    )
    record: dict[str, Any] = {
        "id": case.id,
        "run_id": run_id,
        "failed": None,
        "scenes": len(bare.scenes),
        "script_duration_s": bare.total_duration_s,
        "brief_duration_s": brief.duration_s,
    }
    started = time.monotonic()
    graph = stage.builder().compile(checkpointer=InMemorySaver())
    config: Any = {"configurable": {"thread_id": run_id}}
    state = {
        "run_id": run_id,
        "interview_result": _interview_json(brief, run_id),
        "script_result": ScriptResult(
            script=bare,
            sources=[],
            version=1,
            drafts=[],
            reviews=[],
            run_id=run_id,
            usage=Usage(),
            model_calls=0,
            prompts=[],
        ).model_dump(mode="json"),
    }
    result: StoryboardResult | None = None
    try:
        await graph.ainvoke(state, config, durability="sync")
        pending = await pending_storyboard_approval(graph, config)
        if pending is None:
            raise StoryboardError("the storyboard stage did not pause for approval")
        out = await graph.ainvoke(
            pending.resume({"decision": "approve"}), config, durability="sync"
        )
        result = StoryboardResult.model_validate(out["storyboard_result"])
    except (StoryboardError, LLMError) as exc:
        record["failed"] = f"{type(exc).__name__}: {exc}"
    record["wall_seconds"] = round(time.monotonic() - started, 3)

    entries = [e for e in ledger.entries if e.run_id == run_id]
    totals = ledger.totals(run_id=run_id)

    def biggest(prompt: str, attr: str) -> int:
        values = [getattr(e.tokens, attr) for e in entries if e.labels.get("prompt") == prompt]
        return max(values, default=0)

    record |= {
        "ledger_calls": totals.calls,
        "repair_calls": totals.repair_calls,
        "bible_calls": sum(e.labels.get("prompt") == BIBLE_PROMPT for e in entries),
        "shot_calls": sum(e.labels.get("prompt") == SHOTS_PROMPT for e in entries),
        "input_tokens": totals.tokens.total_input,
        "output_tokens": totals.tokens.output,
        "max_input_bible": biggest(BIBLE_PROMPT, "input"),
        "max_input_shots": biggest(SHOTS_PROMPT, "input"),
        "max_output_shots": biggest(SHOTS_PROMPT, "output"),
        "dollars": str(totals.cost_total),
        "cost_complete": totals.cost_complete,
    }
    if result is None:
        return record
    draft = result.drafts[0]
    board = draft.storyboard
    low, high = duration_bounds(bare.total_duration_s)
    total = board.shot_list.total_duration_s
    record |= {
        "rounds": len(draft.rounds),
        "round_problems": [
            {str(n): found for n, found in r.problems.items()} for r in draft.rounds
        ],
        "scenes_rerun": sum(len(r.scenes_run) for r in draft.rounds[1:]),
        "passed_first": not draft.rounds[0].problems,
        "passed_final": draft.continuity_passed,
        "bible_problems": draft.bible_problems,
        "characters": len(board.bible.characters),
        "shots": len(board.shots),
        "total_duration_s": total,
        "duration_fit": low <= total <= high,
        "storyboard": board.model_dump(mode="json"),
    }
    return record


@dataclass
class StoryboardRun:
    model: ChatModel
    ledger: Ledger
    dataset: BriefDataset
    model_label: str
    effort: Effort | None
    scripts_path: Path = DEFAULT_SCRIPTS
    limit: int | None = None
    ids: Sequence[str] | None = None
    """Run only these cases (before ``limit``); e.g. a fixed subset of the dataset."""
    subset_label: str | None = None
    """How the ``ids`` were chosen, for the stamp (e.g. ``stage-cheap@v1``)."""


def _kinds(cases: Sequence[dict[str, Any]], which: int | None) -> Counter[str]:
    """Problem kinds in round 1 (``which=0``) or the offered round (``None``)."""
    counted: Counter[str] = Counter()
    for c in cases:
        rounds = c["round_problems"]
        chosen = rounds[0] if which == 0 else rounds[-1]
        for found in chosen.values():
            counted.update(problem_kind(p) for p in found)
    return counted


async def run_storyboard_eval(run: StoryboardRun) -> EvalReport:
    scripts, digest = load_scripts(run.scripts_path)
    cases = sorted(run.dataset.cases, key=lambda c: c.id)
    if run.ids is not None:
        wanted = set(run.ids)
        cases = [c for c in cases if c.id in wanted]
    if run.limit is not None:
        cases = cases[: run.limit]
    started = datetime.now(UTC)
    code = source_hash(STAGE_CODE)  # before the runs: the code that ran, not a later edit
    stage = StoryboardStage(run.model, effort=run.effort)
    token = new_id()[:8]
    with_script = [c for c in cases if c.id in scripts]
    records = []
    for i, c in enumerate(with_script, start=1):
        record = await run_storyboard_case(
            c, scripts[c.id], stage=stage, ledger=run.ledger, run_id=f"eval-{token}-{c.id}"
        )
        records.append(record)
        outcome = record["failed"] or f"passed={record.get('passed_final')}"
        print(f"storyboard eval {i}/{len(with_script)} {c.id}: {outcome}", file=sys.stderr)
    n_all, n = len(cases), len(records)
    done = [r for r in records if r["failed"] is None]
    d = len(done)
    rounds = Counter(r["rounds"] for r in done)
    scenes = sum(r["scenes"] for r in done)
    first, final = _kinds(done, 0), _kinds(done, None)
    shots = [r["shots"] for r in done]
    deviation = [abs(r["total_duration_s"] - r["script_duration_s"]) for r in done]
    calls = sum(r["ledger_calls"] for r in records)
    dollars = sum((Decimal(r["dollars"]) for r in records), start=Decimal(0))
    wall = sum(r["wall_seconds"] for r in records)

    def total(key: str, of: Sequence[dict[str, Any]] = records) -> int:
        return sum(r[key] for r in of)

    def biggest(key: str) -> str:
        return str(max((r[key] for r in records), default=0))

    passed_first, passed_final = total("passed_first", done), total("passed_final", done)
    complete = all(r["cost_complete"] for r in records)
    summary_rows = [
        ["cases chosen / with a script in the input report", f"{n_all} / {n}"],
        ["a storyboard was offered for approval", _pct(d, n)],
        ["continuity passed in round 1 (before validator feedback)", _pct(passed_first, d)],
        ["continuity passed on the offered storyboard (after feedback)", _pct(passed_final, d)],
        ["rounds used, mean", f"{mean(r['rounds'] for r in done):.2f}" if done else "-"],
        *[[f"storyboards that used {k} round(s)", _pct(rounds[k], d)] for k in sorted(rounds)],
        ["scene workers sent back (re-runs / scenes)", f"{total('scenes_rerun', done)} / {scenes}"],
        [
            "shots per storyboard, mean (min-max)",
            f"{mean(shots):.1f} ({min(shots)}-{max(shots)})" if shots else "-",
        ],
        ["shots per scene, mean", f"{sum(shots) / scenes:.2f}" if scenes else "-"],
        [
            "duration fit: shot total within ±10% of the script",
            _pct(total("duration_fit", done), d),
        ],
        ["duration deviation from the script, mean s", f"{mean(deviation):.2f}" if done else "-"],
        [
            "bible problems left (storyboards with any)",
            _pct(sum(bool(r["bible_problems"]) for r in done), d),
        ],
    ]
    summary = Table(
        title="Summary",
        note=(
            f"Denominators: {n_all} cases chosen; {n} with an approved script in the input "
            f"report; {d} storyboards offered; {scenes} scenes in those. Continuity is the "
            "stage's deterministic validator (code), not a judge."
        ),
        columns=["metric", "value"],
        rows=summary_rows,
    )
    kinds = Table(
        title="Continuity problems by kind",
        note=(
            f"Problem messages over the {d} offered storyboards: in round 1 (before feedback) "
            "and in the round offered for approval (after feedback)."
        ),
        columns=["kind", "round 1", "offered"],
        rows=[
            [k, str(first[k]), str(final[k])]
            for k in [*(k for k, _ in PROBLEM_KINDS), "other"]
            if first[k] or final[k]
        ]
        or [["(none)", "0", "0"]],
    )
    cost = Table(
        title="Calls, context and cost",
        note=(
            f"Over all {n} cases run. Input tokens are the provider's count of the prompt; the "
            "local model's context window is 4,096 tokens (prompt + output)."
        ),
        columns=["metric", "value"],
        rows=[
            ["provider calls (repair calls)", f"{calls} ({total('repair_calls')})"],
            ["bible calls / shot-writer calls", f"{total('bible_calls')} / {total('shot_calls')}"],
            ["largest bible prompt, input tokens", biggest("max_input_bible")],
            ["largest shot-writer prompt, input tokens", biggest("max_input_shots")],
            ["largest shot-writer answer, output tokens", biggest("max_output_shots")],
            ["tokens in / out", f"{total('input_tokens'):,} / {total('output_tokens'):,}"],
            ["wall seconds total / mean per case", f"{wall:.1f} / {wall / n:.1f}" if n else "-"],
            ["dollars (ledger)", f"${dollars:.4f}" + ("" if complete else " (INCOMPLETE)")],
        ],
    )

    def verdict(r: dict[str, Any], index: int, passed: str) -> str:
        if r["failed"]:
            return "failed"
        found = sum(map(len, r["round_problems"][index].values()))
        return "pass" if r[passed] else f"{found} problems"

    per_case = Table(
        title="Per case",
        note="s (script): the shots' total seconds (the script's).",
        columns=["case", "scenes", "shots", "rounds", "round 1", "offered", "s (script)", "calls"],
        rows=[
            [
                r["id"],
                str(r["scenes"]),
                str(r.get("shots", "-")),
                str(r.get("rounds", "-")),
                verdict(r, 0, "passed_first"),
                verdict(r, -1, "passed_final"),
                f"{r.get('total_duration_s', '-')} ({r['script_duration_s']})",
                str(r["ledger_calls"]),
            ]
            for r in records
        ],
    )
    skipped = [c.id for c in cases if c.id not in scripts]
    subset = (
        f", subset {run.subset_label or 'by id'}"
        if run.ids is not None
        else ""
        if n_all == len(run.dataset.cases)
        else f", the first {n_all} by id"
    )
    path = run.scripts_path.resolve()
    shown = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
    stamp = {
        "date": started.strftime("%Y-%m-%d %H:%M UTC"),
        "dataset": (
            f"{run.dataset.label} ({n_all} of {len(run.dataset.cases)} cases{subset}; "
            "ground-truth briefs)"
        ),
        "scripts": f"{shown} (sha256:{digest}); citations dropped",
        "model": run.model_label,
        "effort": run.effort or "model default",
        "prompts": [f"{p.name}@{p.version}" for p in (stage.bible_prompt, stage.shots_prompt)],
        "continuity rounds (max)": stage.max_rounds,
        "approval": "the first storyboard offered is approved (no revisions)",
        "code": code,
    }
    notes = [f"{r['id']}: failed: {r['failed']}" for r in records if r["failed"]]
    notes += [f"{i}: skipped, no approved script in the input report" for i in skipped]
    return EvalReport(
        eval="storyboard",
        title=f"Storyboard eval: {run.model_label}",
        subject=run.model_label,
        stamp=stamp,
        tables=[summary, kinds, cost, per_case],
        summary={
            "cases": n_all,
            "with_script": n,
            "offered": d,
            "passed_first": sum(r["passed_first"] for r in done),
            "passed_final": sum(r["passed_final"] for r in done),
            "rounds": dict(rounds),
            "problem_kinds_first": dict(first),
            "problem_kinds_final": dict(final),
            "duration_fit": sum(r["duration_fit"] for r in done),
        },
        cases=records,
        notes=notes,
    )
