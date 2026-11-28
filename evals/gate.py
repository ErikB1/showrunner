"""The CI gate: compare a results table (:mod:`evals.results`) with the committed baseline.

Baseline
--------
``evals/baseline/stage-cheap.json`` holds, for every gated metric of the recorded subset,
its count and denominator and a **tolerance in cases** (:func:`tolerance`), plus what the
recording was made with (model, subset, prompt versions). ``showrunner gate
--update-baseline`` writes it from a results file; it is committed with the cassettes it
describes.

Tolerance
---------
In a replay the scores are exact (the same cassettes give the same numbers), so the
tolerance is not for replay noise. It is for what happens when a pull request changes a
prompt or the code: the affected cassettes are re-recorded on the live model, which
samples (Ollama's default temperature), so an unchanged prompt re-recorded gives
somewhat different counts. For a metric of ``k`` out of ``n`` the tolerance is

    ceil(Z * sqrt(2 * n * p * (1 - p))),  p = (k + 1) / (n + 2),  Z = 2

cases: ``Z`` standard deviations of the difference between two independent binomial
samples of size ``n`` (baseline and new recording), with ``p`` smoothed (Laplace) so a
metric at 0 or n still gets a tolerance of at least one case. A drop by **more** than the
tolerance fails; a drop of exactly the tolerance passes. The tolerance is fixed when the
baseline is written (from the baseline's counts), so the same run always gets the same
verdict.

What it can and cannot detect (the committed baseline's tolerances): on the 21 interview
cases 3 cases for a metric at 21/21 and 7 for one near half (cases with all fields
matching, 10/21); on the 11 script cases 3-4 cases; pooled counts are finer: 10 of 168
brief fields (6 points), 7 of 102 questions (7 points), 8 of 44 first-draft code checks
(18 points), 7 of 23 script rounds (30 points), 5 of the storyboards' 12 scenes (42
points). A metric whose worst possible value is within its tolerance (at the baseline's
count) could never fail; :func:`baseline_from` leaves it out and lists it under
``not_gated``, and the results table says so. At this subset that is the per-case
first-draft metric of the script eval (4/11, tolerance 5) and both per-storyboard
continuity rates (1/4 and 2/4, tolerance 3): storyboard continuity is gated only through
the per-scene counts, and with 4 storyboards only a large change fails.

Measured against these: removing the script writer's duration rule tripled the first
drafts that missed the duration (round 1: 2 -> 6 of 11) and moved first-draft code checks
35/44 -> 29/44, "first draft passed every code check" 4/11 -> 1/11 and "rounds rejected by
code" 10/23 -> 19/29, all within tolerance, because the code check and the writer/critic
feedback repair the durations before a script is offered (10/11 offered scripts still
fit): the gate did not catch it. Removing the interview's delegation instruction moved
brief fields 157/168 -> 136/168 and cases with all fields 10/21 -> 2/21: caught (the
evidence: ``evals/reports/gate-exit-check-2026-11-28.md``). Re-recording interview and
script with unchanged prompts moved no metric by more than one case (one sample; it does
not show the false-alarm rate).
Two-sided 2-sigma per metric is about a 2% chance per metric that an unchanged prompt,
re-recorded, fails it by chance; with 17 gated metrics (correlated, so less) a re-recording
can fail somewhere by chance: re-run the recording before believing a single marginal
failure. Counts within a case (fields, rounds) are not independent, so their true noise is
larger than the binomial model says.

Verdicts (:func:`compare`)
--------------------------
* **regression**: the rate moved the bad way by more than the tolerance (fails);
* **improvement**: the good way by more than the tolerance (reported, with the command to
  update the baseline; does not fail);
* **missing**: a baseline metric the results do not have (fails);
* **denominator**: a metric whose denominator is fixed by the subset (cases) has another
  one (fails: the run is not comparable; the subset or the dataset changed);
* **new**: a gated metric not in the baseline (reported; not gated until the baseline is
  updated).

A metric whose denominator is an outcome (rounds, scripts that reached the critic) is
compared by rate, with the tolerance scaled to the baseline's denominator.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from evals.report import ROOT
from evals.results import Metric, SuiteResults, Z, can_fail, tolerance

__all__ = [
    "BASELINE_PATH",
    "UPDATE_COMMAND",
    "Finding",
    "GateResult",
    "Z",
    "baseline_from",
    "compare",
    "load_baseline",
    "render_gate",
    "tolerance",
    "write_baseline",
]

BASELINE_PATH = ROOT / "evals" / "baseline" / "stage-cheap.json"
EPS = 1e-9
UPDATE_COMMAND = "uv run showrunner gate --update-baseline"

Kind = Literal["regression", "improvement", "missing", "denominator", "new", "ok"]


def _pct(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else f"{k}/0"


def baseline_from(results: SuiteResults, z: float = Z) -> dict[str, Any]:
    """A baseline for the gated metrics of ``results``."""
    return {
        "suite": results.suite,
        "tier": results.tier,
        "rule": (
            f"tolerance = ceil({z} * sqrt(2 * n * p * (1 - p))) cases, p = (k + 1) / (n + 2) "
            "(evals/gate.py); a change by more than the tolerance is a regression or an "
            "improvement"
        ),
        "z": z,
        "recorded": {
            k: results.stamp.get(k) for k in ("model", "dataset", "subset", "prompts", "cassettes")
        },
        "metrics": {
            m.name: {
                "label": m.label,
                "numerator": m.numerator,
                "denominator": m.denominator,
                "higher_is_better": m.higher_is_better,
                "fixed_denominator": m.fixed_denominator,
                "tolerance": tolerance(m.numerator, m.denominator, z),
            }
            for m in results.metrics
            if m.gated and can_fail(m, z)
        },
        "not_gated": {
            m.name: (
                f"{m.label}: {m.numerator}/{m.denominator}, tolerance "
                f"{tolerance(m.numerator, m.denominator, z)}: even the worst possible value "
                "would be within the tolerance, so the gate could never fail it at this size"
            )
            for m in results.metrics
            if m.gated and not can_fail(m, z)
        },
    }


def write_baseline(results: SuiteResults, path: Path = BASELINE_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(baseline_from(results), indent=2) + "\n", encoding="utf-8")
    return path


def load_baseline(path: Path = BASELINE_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Finding:
    kind: Kind
    name: str
    message: str


@dataclass
class GateResult:
    findings: list[Finding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return any(f.kind in ("regression", "missing", "denominator") for f in self.findings)

    def of(self, kind: Kind) -> list[Finding]:
        return [f for f in self.findings if f.kind == kind]


def compare(results: SuiteResults, baseline: dict[str, Any]) -> GateResult:
    """The verdict of ``results`` against ``baseline`` (module docstring)."""
    gate = GateResult()
    now = {m.name: m for m in results.metrics}
    for name, base in baseline["metrics"].items():
        k0, n0, tol = base["numerator"], base["denominator"], base["tolerance"]
        higher = base["higher_is_better"]
        label = base["label"]
        run: Metric | None = now.get(name)
        if run is None:
            gate.findings.append(
                Finding(
                    "missing", name, f"MISSING {name} ({label}): in the baseline, not in this run"
                )
            )
            continue
        k1, n1 = run.numerator, run.denominator
        if (base["fixed_denominator"] and n1 != n0) or n1 == 0 or n0 == 0:
            gate.findings.append(
                Finding(
                    "denominator",
                    name,
                    f"DENOMINATOR CHANGED {name} ({label}): baseline {_pct(k0, n0)}, this run "
                    f"{_pct(k1, n1)}: not comparable (the subset, the dataset or the stage "
                    "changed what is counted); re-record and update the baseline",
                )
            )
            continue
        r0, r1 = k0 / n0, k1 / n1
        allowed = tol / n0
        change = (r1 - r0) if higher else (r0 - r1)  # > 0: better
        detail = (
            f"{name} ({label}): {_pct(k0, n0)} -> {_pct(k1, n1)}; tolerance {tol} of {n0} "
            f"({100 * allowed:.0f} points), {'higher' if higher else 'lower'} is better"
        )
        if change < -allowed - EPS:
            gate.findings.append(Finding("regression", name, f"REGRESSION {detail}"))
        elif change > allowed + EPS:
            gate.findings.append(Finding("improvement", name, f"IMPROVEMENT {detail}"))
        else:
            gate.findings.append(Finding("ok", name, f"ok {detail}"))
    unguarded = baseline.get("not_gated") or {}
    for name, why in unguarded.items():
        gate.notes.append(f"not gated: {name} ({why})")
    for name, m in now.items():
        if m.gated and name not in baseline["metrics"] and name not in unguarded:
            gate.findings.append(
                Finding(
                    "new",
                    name,
                    f"NEW {name} ({m.label}): {m.shown()}; not in the baseline, not gated "
                    "until it is updated",
                )
            )
    recorded = baseline.get("recorded") or {}
    for key in ("model", "dataset", "subset"):
        if recorded.get(key) is not None and recorded.get(key) != results.stamp.get(key):
            gate.notes.append(
                f"{key} differs from the baseline's: {recorded.get(key)!r} -> "
                f"{results.stamp.get(key)!r}"
            )
    before = _prompt_map(recorded.get("prompts"))
    after = _prompt_map(results.stamp.get("prompts"))
    changed = [
        f"{n}@{before[n]} -> @{after[n]}"
        for n in sorted(before)
        if n in after and before[n] != after[n]
    ]
    if changed:
        gate.notes.append("prompts changed since the baseline: " + ", ".join(changed))
    return gate


def _prompt_map(prompts: Any) -> dict[str, str]:
    out: dict[str, str] = {}
    for ref in prompts or []:
        name, _, version = str(ref).partition("@")
        out[name] = version
    return out


def render_gate(gate: GateResult, *, results_path: Path | None = None) -> str:
    order: tuple[Kind, ...] = ("regression", "missing", "denominator", "improvement", "new", "ok")
    lines = [f.message for kind in order for f in gate.of(kind)]
    lines += [f"note: {n}" for n in gate.notes]
    checked = sum(f.kind != "new" for f in gate.findings)
    bad = len(gate.of("regression")) + len(gate.of("missing")) + len(gate.of("denominator"))
    if gate.failed:
        lines.append(
            f"GATE FAILED: {bad} of {checked} baseline metrics regressed or are not comparable."
        )
    else:
        lines.append(f"GATE PASSED: {checked} baseline metrics within tolerance.")
    if gate.of("improvement") or gate.of("new") or gate.of("denominator"):
        where = f" --results {results_path}" if results_path is not None else ""
        lines.append(
            "To make this run the new baseline (after checking it is a real change, not "
            f"sampling noise): {UPDATE_COMMAND}{where}"
        )
    return "\n".join(lines)
