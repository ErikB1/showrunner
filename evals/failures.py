"""Counts for the failure analysis (``docs/FAILURES.md``) that no committed report states
directly, recomputed from committed files only (no model, no GPU, no database)::

    uv run python -m evals.failures

Sources (all in the repository):

* the keyframes eval report JSON (``evals/reports/keyframes-ollama-qwen3-8b-2026-11-27.json``):
  per shot outcome, and the stored scores of each accepted keyframe, re-gated here with
  the thresholds stamped in the report;
* the label-set manifest (``evals/datasets/keyframe-labels/manifest.json``): 180 keyframe
  candidates with their current scores, shot scale and subject kinds, gated here with the
  current default gate. The set over-samples gate failures by design, so its rates are
  rates **of the set**, not of the pipeline;
* the storyboard eval report JSON (``evals/reports/storyboard-ollama-qwen3-8b-2026-11-27.json``,
  dataset ``interview-briefs@v1``: 30 briefs, nine of them longer than 60 s);
* the archived finished runs (``evals/datasets/finished-runs/``): their event logs.

Each function returns plain data (tested in ``tests/unit/evals/test_failures.py``);
:func:`render` prints them as Markdown tables.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals.latency import ARCHIVE_DIR, find_runs
from evals.report import REPORTS_DIR, ROOT
from kit.runtime import read_events_jsonl
from studio.scoring import GateConfig, gate
from studio.stages.keyframes import scores_from_json

__all__ = [
    "KEYFRAMES_REPORT",
    "MANIFEST",
    "STORYBOARD_REPORT",
    "best_failing_causes",
    "finished_run_outcomes",
    "labelset_by_scale",
    "load_json",
    "main",
    "narration_split_shapes",
    "render",
    "storyboard_by_length",
]

KEYFRAMES_REPORT = REPORTS_DIR / "keyframes-ollama-qwen3-8b-2026-11-27.json"
STORYBOARD_REPORT = REPORTS_DIR / "storyboard-ollama-qwen3-8b-2026-11-27.json"
MANIFEST = ROOT / "evals" / "datasets" / "keyframe-labels" / "manifest.json"
LONG_BRIEF_S = 60
"""Briefs longer than this were dropped from the dataset in v2 (videos are capped at 60 s)."""


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _gate_config(stamp_gate: Mapping[str, Any]) -> GateConfig:
    return GateConfig(
        min_alignment=float(stamp_gate["min_alignment"]),
        min_character_ratio=float(stamp_gate["min_character_ratio"]),
        min_style_ratio=float(stamp_gate["min_style_ratio"]),
        require_detection=bool(stamp_gate["require_detection"]),
    )


def _failed_checks(scores: Mapping[str, Any], cfg: GateConfig) -> list[str]:
    verdict = gate([scores_from_json(scores)], cfg).verdicts[0]
    return sorted({f.check for f in verdict.failures})


def _cause(checks: Iterable[str]) -> str:
    c = set(checks)
    identity = bool({"character", "detection"} & c)
    if "alignment" in c and identity:
        return "alignment and identity"
    if "alignment" in c:
        return "alignment only"
    if identity:
        return "identity only"
    return "style only" if "style" in c else "none (passed)"


# =========================================================================== keyframes


@dataclass(frozen=True)
class ShotFailure:
    case: str
    shot: str
    cause: str
    revised: bool
    """The shot got a second attempt (a prompt revision); none when only identity failed."""
    characters: tuple[str, ...]


def best_failing_causes(report: Mapping[str, Any]) -> list[ShotFailure]:
    """Every shot kept as its best failing candidate, with what its accepted keyframe
    failed (the report's stored scores, re-gated with the report's own thresholds)."""
    stamped = report["stamp"]["gate"]  # the report stamps it as JSON text
    cfg = _gate_config(json.loads(stamped) if isinstance(stamped, str) else stamped)
    out = []
    for case in report["cases"]:
        for shot in case["shots"]:
            if shot["status"] == "passed":
                continue
            checks = _failed_checks(shot["scores"], cfg)
            out.append(
                ShotFailure(
                    case=case["id"],
                    shot=shot["id"],
                    cause=_cause(checks),
                    revised=shot["attempts"] > 1,
                    characters=tuple(shot["characters"]),
                )
            )
    return out


# =========================================================================== label set


@dataclass
class ScaleCounts:
    items: int = 0
    alignment_fail: int = 0
    characters: int = 0
    """Expected characters on the items (one item can have several)."""
    identity_fail: int = 0
    """Characters whose identity ratio is below the gate's threshold."""
    not_detected: int = 0
    alignment_fail_rank1: int = 0
    """Alignment failures whose own prompt still scores highest among the storyboard's
    prompts (``extra.alignment_rank == 1``)."""


def labelset_by_scale(manifest: Mapping[str, Any]) -> dict[str, dict[str, ScaleCounts]]:
    """Gate outcomes of the 180 label-set items on their current scores and the current
    default gate, by shot scale (``close`` / ``medium`` / ``wide``) and by character kind
    (``human`` / ``animal`` / ``other``)."""
    cfg = GateConfig()
    by_scale: dict[str, ScaleCounts] = defaultdict(ScaleCounts)
    by_kind: dict[str, ScaleCounts] = defaultdict(ScaleCounts)
    for item in manifest["items"]:
        scores = item["current"]["scores"]
        checks = _failed_checks(scores, cfg)
        row = by_scale[item["scale"]]
        row.items += 1
        if "alignment" in checks:
            row.alignment_fail += 1
            if (item["current"].get("extra") or {}).get("alignment_rank") == 1.0:
                row.alignment_fail_rank1 += 1
        kinds = {c["name"]: c["kind"] for c in item["characters"]}
        for ch in scores.get("characters") or []:
            failed = ch["ratio"] is None or ch["ratio"] < cfg.min_character_ratio
            for row in (by_scale[item["scale"]], by_kind[kinds.get(ch["name"], "other")]):
                row.characters += 1
                row.identity_fail += int(failed)
                row.not_detected += int(not ch["detected"])
    return {"scale": dict(by_scale), "kind": dict(by_kind)}


# =========================================================================== storyboard


@dataclass
class LengthCounts:
    cases: int = 0
    passed_first: int = 0
    passed_final: int = 0
    problems_first: int = 0
    problems_final: int = 0


def storyboard_by_length(report: Mapping[str, Any]) -> dict[str, LengthCounts]:
    """Continuity outcomes of the v1 storyboard eval split at :data:`LONG_BRIEF_S`."""
    out: dict[str, LengthCounts] = {
        f"brief <= {LONG_BRIEF_S} s": LengthCounts(),
        f"brief > {LONG_BRIEF_S} s": LengthCounts(),
    }
    for case in report["cases"]:
        key = f"brief {'<=' if case['brief_duration_s'] <= LONG_BRIEF_S else '>'} {LONG_BRIEF_S} s"
        row = out[key]
        row.cases += 1
        row.passed_first += int(bool(case["passed_first"]))
        row.passed_final += int(bool(case["passed_final"]))
        rounds = case["round_problems"]
        if rounds:
            row.problems_first += sum(len(v) for v in rounds[0].values())
            row.problems_final += sum(len(v) for v in rounds[-1].values())
    return out


_SPLIT = re.compile(r"""word for word: (['"])(.*?)\1; the shots say (['"])(.*)\3$""", re.S)
SPLIT_SHAPES = (
    "scene narration repeated",
    "scene has no narration, shots add some",
    "longer (other words added)",
    "shorter (words dropped)",
    "same length, other words",
    "message not parsed",
)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("\\", ""))  # repr's escapes


def _split_shape(message: str) -> str:
    m = _SPLIT.search(message)
    if m is None:
        return SPLIT_SHAPES[5]
    want, got = _words(m[2]), _words(m[4])
    n = len(want)
    if not want:
        return SPLIT_SHAPES[1]
    if len(got) >= 2 * n and got[:n] == want and got[n : 2 * n] == want:
        return SPLIT_SHAPES[0]
    if len(got) > n:
        return SPLIT_SHAPES[2]
    if len(got) < n:
        return SPLIT_SHAPES[3]
    return SPLIT_SHAPES[4]


def narration_split_shapes(report: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    """The storyboard validator's "narration split" messages (the shots' narration, joined,
    must be the scene's word for word), by what the shot writers did instead: in round 1
    and in the round offered for approval."""
    out: dict[str, dict[str, int]] = {"round 1": {}, "offered": {}}
    for case in report["cases"]:
        rounds = case["round_problems"]
        if not rounds:
            continue
        for key, rnd in (("round 1", rounds[0]), ("offered", rounds[-1])):
            for messages in rnd.values():
                for msg in messages:
                    if "word for word" in msg:
                        shape = _split_shape(msg)
                        out[key][shape] = out[key].get(shape, 0) + 1
    return out


# =========================================================================== finished runs


@dataclass
class RunOutcome:
    run_id: str
    keyframes: int = 0
    keyframes_failed: int = 0
    """Keyframes accepted although no candidate passed the gate (best failing)."""
    failed_jobs: tuple[str, ...] = ()
    """``kind: error type`` of every media job that failed (and was retried)."""


def finished_run_outcomes(directories: Sequence[Path] = (ARCHIVE_DIR,)) -> list[RunOutcome]:
    """Per archived finished run: accepted keyframes, how many of them failed the gate,
    and the media jobs that failed (pass 1)."""
    out = []
    for folder in find_runs(directories):
        if not folder.finished:
            continue
        row = RunOutcome(folder.run_id)
        failed: list[str] = []
        for e in read_events_jsonl(folder.events_path):
            if ":p2" in e.invocation_id or ":p3" in e.invocation_id:
                continue
            data = e.model_dump(mode="json")
            if e.type == "artifact_accepted":
                row.keyframes += 1
                row.keyframes_failed += int(not data.get("passed", True))
            elif e.type == "media_job_failed":
                error = data.get("error") or {}
                failed.append(f"{data.get('kind')}: {error.get('type')}")
        row.failed_jobs = tuple(failed)
        out.append(row)
    return out


# =========================================================================== rendering


def _pct(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else f"{k}/0"


def _table(columns: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return [*lines, ""]


def render() -> str:
    keyframes = load_json(KEYFRAMES_REPORT)
    manifest = load_json(MANIFEST)
    storyboard = load_json(STORYBOARD_REPORT)
    out = ["# Failure counts (evals/failures.py)", ""]

    shots = best_failing_causes(keyframes)
    total = sum(len(c["shots"]) for c in keyframes["cases"])
    causes = Counter(s.cause for s in shots)
    out += [
        f"## Keyframes kept as best failing, by cause ({KEYFRAMES_REPORT.relative_to(ROOT)})",
        "",
        f"{len(shots)} of {total} shots; the accepted keyframe's failed checks, re-gated "
        "from its stored scores with the report's thresholds.",
        "",
    ]
    out += _table(
        ["cause", "shots", "of which revised (a second attempt)"],
        [
            [cause, str(n), str(sum(1 for s in shots if s.cause == cause and s.revised))]
            for cause, n in causes.most_common()
        ],
    )
    per_case = Counter(s.case for s in shots)
    out += _table(
        ["case", "best-failing shots", "causes"],
        [
            [
                case,
                str(n),
                ", ".join(
                    f"{c} {k}" for c, k in Counter(s.cause for s in shots if s.case == case).items()
                ),
            ]
            for case, n in per_case.most_common()
        ],
    )

    groups = labelset_by_scale(manifest)
    out += [
        f"## Label set by shot scale and character kind ({MANIFEST.relative_to(ROOT)})",
        "",
        "Current scores, current default gate (uncalibrated). The set over-samples gate "
        "failures, so these are rates of the set, not of the pipeline. Identity: per "
        "expected character on the item.",
        "",
    ]
    out += _table(
        [
            "scale",
            "items",
            "alignment fails",
            "of those, own prompt ranked first",
            "characters",
            "identity fails",
            "not detected",
        ],
        [
            [
                scale,
                str(r.items),
                _pct(r.alignment_fail, r.items),
                str(r.alignment_fail_rank1),
                str(r.characters),
                _pct(r.identity_fail, r.characters),
                _pct(r.not_detected, r.characters),
            ]
            for scale, r in sorted(groups["scale"].items())
        ],
    )
    out += _table(
        ["character kind", "characters", "identity fails", "not detected"],
        [
            [
                kind,
                str(r.characters),
                _pct(r.identity_fail, r.characters),
                _pct(r.not_detected, r.characters),
            ]
            for kind, r in sorted(groups["kind"].items())
        ],
    )

    lengths = storyboard_by_length(storyboard)
    out += [
        f"## Storyboard continuity by brief length ({STORYBOARD_REPORT.relative_to(ROOT)})",
        "",
        "Dataset interview-briefs@v1 (30 briefs; the nine longer than 60 s were removed in "
        "v2). Problems: validator messages in round 1 and in the offered round.",
        "",
    ]
    out += _table(
        ["briefs", "cases", "passed round 1", "passed offered", "problems round 1", "offered"],
        [
            [
                k,
                str(r.cases),
                _pct(r.passed_first, r.cases),
                _pct(r.passed_final, r.cases),
                str(r.problems_first),
                str(r.problems_final),
            ]
            for k, r in lengths.items()
        ],
    )

    shapes = narration_split_shapes(storyboard)
    out += [
        "Narration-split problems by what the shot writers did instead (same report):",
        "",
    ]
    out += _table(
        ["shape", "round 1", "offered"],
        [
            [shape, str(shapes["round 1"].get(shape, 0)), str(shapes["offered"].get(shape, 0))]
            for shape in SPLIT_SHAPES
        ],
    )

    runs = finished_run_outcomes()
    out += [
        "## Archived finished runs (evals/datasets/finished-runs)",
        "",
        "Pass 1 of each run: accepted keyframes that failed the gate (kept as best failing) "
        "and media jobs that failed and were retried.",
        "",
    ]
    out += _table(
        ["run", "keyframes", "accepted failing", "failed media jobs"],
        [
            [
                r.run_id,
                str(r.keyframes),
                str(r.keyframes_failed),
                ", ".join(r.failed_jobs) or "-",
            ]
            for r in runs
        ],
    )
    k = sum(r.keyframes for r in runs)
    f = sum(r.keyframes_failed for r in runs)
    out += [f"All {len(runs)} runs: {_pct(f, k)} accepted keyframes failed the gate.", ""]
    return "\n".join(out)


def main() -> int:
    print(render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
