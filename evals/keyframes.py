"""Keyframes eval: the keyframes stage on the approved storyboards of the storyboard eval.

For each case of the brief dataset (the first ``--limit`` by id) the stage
(:class:`studio.stages.keyframes.KeyframesStage`) runs on that case's storyboard from a
storyboard eval report (``evals/reports/storyboard-*.json``: the storyboards the
storyboard stage drew on the same LLM; the file and its sha256 are in the stamp) and the
ground-truth brief's aspect ratio. Taking the storyboards from a stored report measures
the keyframes stage alone: every run sees the same storyboards, and nothing upstream is
paid again.

The stack is the pipeline's: FLUX.2 klein 4B (``media`` extra) through the job table
(Postgres when ``SHOWRUNNER_DATABASE_URL`` is set, schema ``media``, else in memory) with
images in ``--images``, the local scorers, the uncalibrated default gate and the LLM for
prompt revisions. The cases run in **lockstep by phase** (every case's references, then
every case's candidates, then all the scoring, then all the revisions, ...), so the GPU
swaps models a handful of times for the whole eval instead of per case.

Measured, with the denominators in each table: the gate pass rate per shot on the first
attempt (before any retry) and after the retries; how many first-attempt failures a
revision fixed; per-candidate pass rates and which checks failed; the scores of the
accepted keyframes (alignment, identity ratio per character on screen, style ratio);
names without a bible entry; images, seconds per image, revision calls; and the
trajectory assertions (:mod:`evals.trajectory`) on each case's events. The gate's
thresholds are uncalibrated and the scorers are models judging another model's images:
these numbers say what the gate decided, not whether a human would agree (that needs the
hand labels).
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.datasets import BriefCase, BriefDataset, case_brief
from evals.report import REPORTS_DIR, ROOT, EvalReport, Table, source_hash
from evals.trajectory import scored_before_accepted
from kit.llm.adapters.base import ChatModel
from kit.llm.ledger import Ledger
from kit.llm.types import Effort
from kit.runtime import MemoryEventSink, new_id
from studio.media import JobRunner, JobStore
from studio.schemas import Storyboard
from studio.scoring import CharacterRefs, GateConfig, ImageEmbedder, KeyframeScorer
from studio.stages.keyframes import (
    REVISE_PROMPT,
    SUBJECT_PROMPT,
    ImageModel,
    KeyframesConfig,
    KeyframesStage,
    KeyframesWork,
    ShotKeyframe,
)

__all__ = [
    "DEFAULT_STORYBOARDS",
    "FAILURE_KINDS",
    "KeyframesRun",
    "failure_kind",
    "headline",
    "load_storyboards",
    "run_keyframes_eval",
    "select_cases",
    "shot_record",
]

STAGE_CODE = (
    "studio/stages/keyframes.py",
    "studio/prompts/keyframes/*.j2",
    "studio/scoring/*.py",
    "studio/media/*.py",
)
DEFAULT_STORYBOARDS = REPORTS_DIR / "storyboard-ollama-qwen3-8b-2026-11-27.json"
FAILURE_KINDS: tuple[tuple[str, str], ...] = (
    ("alignment", r"does not match the prompt"),
    ("character", r"does not look like the character"),
    ("detection", r"was not found in the image"),
    ("style", r"style drifts"),
)


def failure_kind(reason: str) -> str:
    return next((k for k, p in FAILURE_KINDS if re.search(p, reason)), "other")


def load_storyboards(path: Path) -> tuple[dict[str, Storyboard], str]:
    """Each case's storyboard in a storyboard eval report, and the file's sha256 (12 hex)."""
    raw = path.read_bytes()
    data = json.loads(raw)
    boards = {
        c["id"]: Storyboard.model_validate(c["storyboard"])
        for c in data["cases"]
        if c.get("storyboard")
    }
    return boards, hashlib.sha256(raw).hexdigest()[:12]


def select_cases(
    dataset: BriefDataset,
    max_seconds: int | None = None,
    per_duration: int | None = None,
    limit: int | None = None,
) -> tuple[list[BriefCase], dict[str, str]]:
    """The cases to run, by id: those whose ground-truth brief lasts at most
    ``max_seconds``, then the first ``per_duration`` of each brief duration (a spread
    across lengths), then the first ``limit``; and every left-out case with the reason."""
    chosen: list[BriefCase] = []
    excluded: dict[str, str] = {}
    per: Counter[int] = Counter()
    for case in sorted(dataset.cases, key=lambda c: c.id):
        seconds = case_brief(case).duration_s
        if max_seconds is not None and seconds > max_seconds:
            excluded[case.id] = f"{seconds} s video: longer than --max-seconds {max_seconds}"
        elif per_duration is not None and per[seconds] >= per_duration:
            excluded[case.id] = f"{seconds} s: {per_duration} case(s) of that length already chosen"
        elif limit is not None and len(chosen) >= limit:
            excluded[case.id] = f"beyond --limit {limit}"
        else:
            per[seconds] += 1
            chosen.append(case)
    return chosen, excluded


def _selection(run: KeyframesRun) -> str:
    parts = ["by id"]
    if run.max_seconds is not None:
        parts.append(f"briefs of at most {run.max_seconds} s")
    if run.per_duration is not None:
        parts.append(f"the first {run.per_duration} per brief duration")
    if run.limit is not None:
        parts.append(f"at most {run.limit}")
    return ", ".join(parts)


@dataclass
class KeyframesRun:
    """What the eval runs on."""

    model: ChatModel
    ledger: Ledger
    images: ImageModel
    scorer: KeyframeScorer
    jobs: JobStore
    artifacts: Any
    dataset: BriefDataset
    model_label: str
    image_label: str
    effort: Effort | None = None
    storyboards_path: Path = DEFAULT_STORYBOARDS
    limit: int | None = None
    max_seconds: int | None = None
    """Leave out briefs longer than this (longer briefs have more shots, so more images)."""
    per_duration: int | None = None
    """At most this many cases per brief duration (a spread across lengths)."""
    compare: Path | None = None
    """An earlier keyframes report (.json) to compare against."""
    config: KeyframesConfig | None = None
    release_llm: Callable[[], Any] | None = None
    jobs_label: str = "in memory"
    compare_identity: ImageEmbedder | None = None
    """Other identity features (DINOv2) scored on the same crops, side by side with the
    scorer's own (:func:`identity_comparison`); None: no comparison."""
    compare_identity_threshold: float = 0.6
    """The ratio threshold ``compare_identity`` was used with in the gate."""


def shot_record(shot: ShotKeyframe) -> dict[str, Any]:
    """One shot's numbers: first-attempt and final gate result, failures, scores."""
    first = shot.attempts[0] if shot.attempts else None
    accepted = shot.candidate(shot.accepted) if shot.accepted else None
    scores = accepted.scores if accepted is not None else None
    return {
        "id": shot.id,
        "characters": shot.characters,
        "extras": shot.extras,
        "status": shot.status,
        "attempts": len(shot.attempts),
        "accepted_attempt": shot.accepted_attempt,
        "passed_first": bool(first and first.best),
        "first_candidates": len(first.candidates) if first else 0,
        "first_passing": sum(bool(c.passed) for c in first.candidates) if first else 0,
        "first_failures": (
            sorted({failure_kind(r) for c in first.candidates for r in c.failures}) if first else []
        ),
        "candidates": [
            {
                "attempt": a.number,
                "passed": c.passed,
                "kinds": [failure_kind(r) for r in c.failures],
            }
            for a in shot.attempts
            for c in a.candidates
        ],
        "prompts": [a.prompt for a in shot.attempts],
        "accepted": shot.accepted,
        "scores": scores,
    }


def _comparison(run: KeyframesRun, records: Sequence[dict[str, Any]]) -> list[Table]:
    """A before / after table against an earlier report (``--compare``)."""
    if run.compare is None:
        return []
    before = headline(json.loads(run.compare.read_text())["cases"])
    after = headline(records)
    return [
        Table(
            "This run against an earlier one",
            ["metric", f"earlier: {_shown(run.compare)}", "this run"],
            [[k, before[k], after[k]] for k in after],
            note=(
                "The same metrics from the earlier report's per-case results (its own "
                "denominators), e.g. before a fix to the stage."
            ),
        )
    ]


def _shown(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _pct(n: int, d: int) -> str:
    return f"{n}/{d} ({100 * n / d:.0f}%)" if d else f"{n}/0"


def _spread(values: Sequence[float]) -> str:
    if not values:
        return "-"
    return (
        f"{statistics.median(values):.3f} [{min(values):.3f}, {max(values):.3f}] (n={len(values)})"
    )


async def run_keyframes_eval(run: KeyframesRun) -> EvalReport:
    code = source_hash(list(STAGE_CODE))  # the code that runs, before any later edit
    boards, digest = load_storyboards(run.storyboards_path)
    cases, excluded = select_cases(run.dataset, run.max_seconds, run.per_duration, run.limit)
    chosen = [c for c in cases if c.id in boards]
    stage = KeyframesStage(
        run.model,
        images=run.images,
        scorer=run.scorer,
        runner=JobRunner(run.jobs, run.artifacts, run.ledger),
        config=run.config,
        effort=run.effort,
        release_llm=run.release_llm,
        progress=lambda line: print(line, flush=True),
    )
    sinks: dict[str, MemoryEventSink] = {}
    works: dict[str, KeyframesWork] = {}
    for case in chosen:
        run_id = new_id(f"eval-keyframes-{case.id}-")
        works[case.id] = stage.new_work(
            boards[case.id], run_id=run_id, aspect_ratio=case_brief(case).aspect_ratio
        )
        sinks[case.id] = MemoryEventSink()
    started = time.monotonic()
    phase_seconds: dict[str, float] = {}
    while not all(w.done for w in works.values()):
        for phase in ("subjects", "references", "generate", "score", "revise"):
            t0 = time.monotonic()
            for case_id in works:
                if works[case_id].phase == phase:
                    print(f"[{case_id}] {phase}", flush=True)
                stage.event_sinks = (sinks[case_id],)
                while works[case_id].phase == phase:  # revise: one step per revision
                    works[case_id] = await stage.step(works[case_id])
            phase_seconds[phase] = phase_seconds.get(phase, 0.0) + time.monotonic() - t0
    wall = time.monotonic() - started
    await stage.free(images=True)
    identity_tables: list[Table] = []
    if run.compare_identity is not None:
        identity_tables = await identity_comparison(run, list(works.values()))
        unload = getattr(run.compare_identity, "unload", None)
        if callable(unload):
            unload()
    await stage.free(scorer=True)

    records: list[dict[str, Any]] = []
    for case in chosen:
        work = works[case.id]
        entries = [e for e in run.ledger.entries if e.run_id == work.run_id]
        media = [e for e in entries if e.media is not None and not e.cache_hit]
        trajectory = {"scored_before_accepted": scored_before_accepted(sinks[case.id].events)}
        records.append(
            {
                "id": case.id,
                "run_id": work.run_id,
                "aspect_ratio": case_brief(case).aspect_ratio,
                "size": f"{work.width}x{work.height}",
                "characters": [r.name for r in work.references],
                "references": {r.name: r.digests for r in work.references},
                "shots": [shot_record(s) for s in work.shots],
                "generated": work.generated,
                "cache_hits": work.cache_hits,
                "revision_calls": work.revision_calls,
                "subject_calls": work.subject_calls,
                "queries": {r.name: r.query for r in work.references},
                "image_seconds": [e.latency_ms / 1000 for e in media if e.latency_ms],
                "trajectory": trajectory,
            }
        )
    return _report(run, records, chosen_ids=[c.id for c in chosen], n_cases=len(cases),
                   digest=digest, wall=wall, phases=phase_seconds, code=code,
                   excluded=excluded, extra=identity_tables)  # fmt: skip


PERSON_WORDS = frozenset(
    {"woman", "man", "boy", "girl", "person", "child", "lady", "gentleman", "teenager", "kid"}
)
"""A character whose detector query has one of these words is a person (for the
person-versus-person identity table)."""


def _is_person(query: str | None) -> bool:
    return bool(query) and not PERSON_WORDS.isdisjoint(re.findall(r"[a-z]+", query.lower()))


class _CachedDetector:
    """The scorer's detector with answers kept per (image, query): the comparison asks
    the same question once per feature set."""

    def __init__(self, detector: Any) -> None:
        self.detector = detector
        self.name = detector.name
        self._seen: dict[tuple[str, str], Any] = {}

    def detect(self, image: bytes, query: str) -> Any:
        key = (hashlib.sha256(image).hexdigest(), query)
        if key not in self._seen:
            self._seen[key] = self.detector.detect(image, query)
        return self._seen[key]


async def identity_comparison(run: KeyframesRun, works: Sequence[KeyframesWork]) -> list[Table]:
    """The scorer's identity features and ``run.compare_identity`` side by side on this
    run's own images: every scored candidate against its own characters' references
    (positives) and against every person character of the other storyboards (negatives:
    another person, another story)."""
    assert run.compare_identity is not None
    detector = _CachedDetector(run.scorer.detector) if run.scorer.detector else None
    feature_sets = [
        ("scorer", run.scorer.identity, GateConfig().min_character_ratio),
        ("compare", run.compare_identity, run.compare_identity_threshold),
    ]
    # (work index, character) -> its references per feature set
    chars: list[tuple[int, str, str | None, list[str]]] = [
        (i, r.name, r.query, r.scoring)
        for i, w in enumerate(works)
        for r in w.references
        if len(set(r.scoring)) >= 2
    ]
    cands = [
        (i, c.digest, set(shot.characters))
        for i, w in enumerate(works)
        for shot in w.shots
        for a in shot.attempts
        for c in a.candidates
        if c.scores is not None
    ]
    rows = []
    for key, embedder, threshold in feature_sets:
        scorer = KeyframeScorer(
            run.artifacts,
            alignment=run.scorer.alignment,
            identity=embedder,
            aesthetic=run.scorer.aesthetic,
            detector=detector,
        )
        refs: dict[tuple[int, str], CharacterRefs] = {}
        for i, name, query, scoring in chars:
            refs[(i, name)] = await scorer.character_refs(name, scoring, query=query)
        own: dict[str, list[float]] = {"all": [], "person": []}
        other: list[float] = []
        for i, digest, on_screen in cands:
            image = await run.artifacts.get(digest)
            for j, name, query, _ in chars:
                mine = j == i and name in on_screen
                negative = j != i and _is_person(query)
                if not (mine or negative):
                    continue
                score = scorer.identity_score(image, refs[(j, name)])
                if mine:
                    own["all"].append(score.ratio)
                    if _is_person(query):
                        own["person"].append(score.ratio)
                else:
                    if any(_is_person(q) and n in on_screen
                           for k, n, q, _ in chars if k == i):  # fmt: skip
                        other.append(score.ratio)
        label = embedder.name.split("@")[0]
        own_p = own["person"]
        rows.append(
            [
                label + (" (the gate's)" if key == "scorer" else " (before the fix)"),
                f"{len(own_p)} / {len(other)}",
                f"{_auc(own_p, other):.3f}" if own_p and other else "-",
                f"{threshold:g}",
                _pct(sum(r >= threshold for r in own_p), len(own_p)),
                _pct(sum(r >= threshold for r in other), len(other)),
                f"{max(other):.3f}" if other else "-",
                _pct(sum(r >= threshold for r in own["all"]), len(own["all"])),
            ]
        )
    return [
        Table(
            "Identity features side by side: person versus person",
            [
                "features",
                "own / other (person crops)",
                "AUC",
                "threshold",
                "own pass",
                "other-person pass",
                "other-person max",
                "own pass, all characters",
            ],
            rows,
            note=(
                "Every scored candidate of this run, cropped by the detector as the gate "
                "does, against its own on-screen characters' references (own) and against "
                "every person character of the other storyboards (other: another person "
                "from another story, so another style too; only candidates showing a "
                "person). Persons: detector queries with a word such as woman, man, boy. "
                "Ratios to the references' mutual similarity, each feature set at the "
                "threshold the gate used it with. 'Own' is what the image model was asked "
                "for and conditioned on, not a human label: some own candidates may "
                "really not show the character."
            ),
        )
    ]


def _auc(positives: Sequence[float], negatives: Sequence[float]) -> float:
    """P(positive > negative), ties one half."""
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def headline(records: Sequence[dict[str, Any]]) -> dict[str, str]:
    """The comparable numbers of a run's per-case records (this report's ``cases``)."""
    shots = [s for r in records for s in r["shots"]]
    failed = [s for s in shots if not s["passed_first"] and s["first_candidates"]]
    first = [c for s in shots for c in s["candidates"] if c["attempt"] == 1]
    chars = [c for s in shots if s["scores"] for c in s["scores"]["characters"]]
    return {
        "shots passing on the first attempt": _pct(
            sum(s["passed_first"] for s in shots), len(shots)
        ),
        "shots passing after retries": _pct(
            sum(s["status"] == "passed" for s in shots), len(shots)
        ),
        "first-attempt failures fixed by a revision": _pct(
            sum(s["status"] == "passed" for s in failed if s["attempts"] > 1),
            sum(1 for s in failed if s["attempts"] > 1),
        ),
        "first-attempt failures ended without a revision (only identity failed)": _pct(
            sum(1 for s in failed if s["attempts"] == 1 and s["status"] == "failed"),
            len(failed),
        ),
        "first-attempt candidates failing identity": _pct(
            sum("character" in c["kinds"] for c in first), len(first)
        ),
        "first-attempt candidates failing alignment": _pct(
            sum("alignment" in c["kinds"] for c in first), len(first)
        ),
        "character detected on the accepted keyframe": _pct(
            sum(c["detected"] for c in chars), len(chars)
        ),
        "identity ratio, accepted (median)": (
            f"{statistics.median(c['ratio'] for c in chars):.3f}" if chars else "-"
        ),
    }


def _report(
    run: KeyframesRun,
    records: list[dict[str, Any]],
    *,
    chosen_ids: list[str],
    n_cases: int,
    digest: str,
    wall: float,
    phases: dict[str, float],
    code: str,
    excluded: dict[str, str],
    extra: Sequence[Table] = (),
) -> EvalReport:
    shots = [s for r in records for s in r["shots"]]
    n = len(shots)
    first_pass = sum(s["passed_first"] for s in shots)
    final_pass = sum(s["status"] == "passed" for s in shots)
    failed_first = [s for s in shots if not s["passed_first"] and s["first_candidates"]]
    retried = [s for s in failed_first if s["attempts"] > 1]
    fixed = sum(s["status"] == "passed" for s in retried)
    best_failing = sum(s["status"] == "failed" for s in shots)
    none = sum(s["status"] == "no_keyframe" for s in shots)
    cands = [c for s in shots for c in s["candidates"]]
    first_cands = [c for c in cands if c["attempt"] == 1]
    later_cands = [c for c in cands if c["attempt"] > 1]
    kinds = Counter(k for c in first_cands for k in set(c["kinds"]))
    accepted = [s["scores"] for s in shots if s["scores"]]
    passed_scores = [s["scores"] for s in shots if s["scores"] and s["status"] == "passed"]
    ratios = [c["ratio"] for sc in accepted for c in sc["characters"]]
    detected = [c["detected"] for sc in accepted for c in sc["characters"]]
    style = [sc["style"]["ratio"] for sc in accepted if sc.get("style")]
    names = sum(len(s["characters"]) + len(s["extras"]) for s in shots)
    extras = sum(len(s["extras"]) for s in shots)
    seconds = [x for r in records for x in r["image_seconds"]]
    generated = sum(r["generated"] for r in records)
    revisions = sum(r["revision_calls"] for r in records)
    traj_ok = {
        "scored_before_accepted": sum(
            not r["trajectory"]["scored_before_accepted"] for r in records
        )
    }
    cfg = run.config or KeyframesConfig()
    gate_cfg = GateConfig()

    summary_rows = [
        ["storyboards (cases chosen / with a storyboard)", f"{len(records)} / {n_cases}"],
        ["shots", str(n)],
        ["shots passing the gate on the first attempt (before retries)", _pct(first_pass, n)],
        ["shots passing after retries (final)", _pct(final_pass, n)],
        ["first-attempt failures fixed by a revision", _pct(fixed, len(retried))],
        [
            "first-attempt failures not revised (only identity failed)",
            _pct(len(failed_first) - len(retried), len(failed_first)),
        ],
        ["shots kept as the best failing candidate", _pct(best_failing, n)],
        ["shots without a keyframe", _pct(none, n)],
        [
            "candidates passing, first attempt / later attempts",
            f"{_pct(sum(bool(c['passed']) for c in first_cands), len(first_cands))} / "
            f"{_pct(sum(bool(c['passed']) for c in later_cands), len(later_cands))}",
        ],
    ]
    score_rows = [
        ["alignment (SigLIP 2), accepted keyframes", _spread([s["alignment"] for s in accepted])],
        ["alignment, accepted and passed", _spread([s["alignment"] for s in passed_scores])],
        ["identity ratio per character on screen, accepted", _spread(ratios)],
        ["character detected on the accepted keyframe", _pct(sum(detected), len(detected))],
        ["style ratio (CSD), accepted", _spread(style)],
        ["aesthetic (LAION), accepted", _spread([s["aesthetic"] for s in accepted])],
    ]
    fail_rows = [
        [kind, _pct(kinds.get(kind, 0), len(first_cands))]
        for kind, _ in FAILURE_KINDS
        if kind != "detection" or gate_cfg.require_detection
    ]
    cost_rows = [
        ["images generated (provider calls) / from the job table",
         f"{generated} / {sum(r['cache_hits'] for r in records)}"],
        ["seconds per generated image (ledger latency)", _spread(seconds)],
        ["prompt revision calls (LLM)", str(revisions)],
        ["character subject calls (LLM)", str(sum(r.get("subject_calls", 0) for r in records))],
        ["shot character names without a bible entry (extras)", _pct(extras, names)],
        ["wall seconds total", f"{wall:.0f}"],
        ["wall seconds per phase", ", ".join(f"{k} {v:.0f}" for k, v in phases.items())],
        ["dollars (ledger)", f"${run.ledger.cost():.4f}"],
    ]  # fmt: skip
    traj_rows = [[k, _pct(v, len(records))] for k, v in traj_ok.items()]
    per_case = [
        [
            r["id"],
            r["size"],
            str(len(r["shots"])),
            ", ".join(r["characters"]) or "-",
            str(sum(s["passed_first"] for s in r["shots"])),
            str(sum(s["status"] == "passed" for s in r["shots"])),
            str(sum(s["status"] == "failed" for s in r["shots"])),
            str(r["generated"]),
            str(r["revision_calls"]),
        ]
        for r in records
    ]
    date = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    subset = "" if n_cases == len(run.dataset.cases) else f", chosen as: {_selection(run)}"
    tables = [
        Table(
            "Gate pass rate and the effect of retries",
            ["metric", "value"],
            summary_rows,
            note=(
                f"Denominators: {n} shots in {len(records)} storyboards; a shot passes when one "
                f"of its candidates passes every gate check. Candidates per attempt: "
                f"{cfg.candidates}; attempts per shot at most {cfg.max_attempts} (one prompt "
                f"revision by the LLM from the gate's reasons, none when only identity failed). "
                f"'Fixed by a revision': of the shots whose first-attempt candidates all "
                f"failed and that got a revision, how many passed later."
            ),
        ),
        Table(
            "Scores of the accepted keyframes",
            ["metric", "median [min, max] (n)"],
            score_rows,
            note=(
                "Accepted: the gate's best passing candidate, or the best failing one when none "
                "passed. Identity and style are ratios to the references' own mutual similarity "
                f"(gate thresholds: alignment >= {gate_cfg.min_alignment}, identity >= "
                f"{gate_cfg.min_character_ratio}x, style >= {gate_cfg.min_style_ratio}x; "
                "uncalibrated)."
            ),
        ),
        Table(
            "Why first-attempt candidates failed",
            ["check", "candidates failing it / first-attempt candidates"],
            fail_rows,
            note="A candidate can fail several checks.",
        ),
        Table("Work, time and cost", ["metric", "value"], cost_rows),
        Table(
            "Trajectory assertions (per storyboard, on its events and ledger)",
            ["assertion", "storyboards where it held"],
            traj_rows,
            note=(
                "Here only 'a score was recorded before the keyframe was accepted': the eval "
                "has no storyboard approval and no budget (local models, $0); 'no media before "
                "the approval' and 'within budget' are checked on pipeline runs (the Postgres "
                "CLI tests and the live run)."
            ),
        ),
        *_comparison(run, records),
        *extra,
        Table(
            "Cases left out",
            ["case", "why"],
            [[k, v] for k, v in excluded.items()] or [["-", "none"]],
            note=(
                f"{len(excluded)} of {len(run.dataset.cases)} dataset cases left out by the "
                "eval's options (the dataset itself is unchanged)."
            ),
        ),
        Table(
            "Per case",
            [
                "case",
                "size",
                "shots",
                "characters",
                "pass 1st",
                "pass final",
                "best failing",
                "images",
                "revisions",
            ],
            per_case,
        ),
    ]
    return EvalReport(
        eval="keyframes",
        title=f"Keyframes eval: {run.image_label}, revisions by {run.model_label}",
        subject=run.model_label,
        stamp={
            "date": date,
            "dataset": (
                f"{run.dataset.label} ({n_cases} of {len(run.dataset.cases)} cases{subset})"
            ),
            "storyboards": f"{_shown(run.storyboards_path)} (sha256:{digest})",
            "image model": run.image_label,
            "scorers": [
                f"alignment: {run.scorer.alignment.name}",
                f"identity: {run.scorer.identity.name}",
                f"aesthetic: {run.scorer.aesthetic.name}",
                f"detector: {run.scorer.detector.name if run.scorer.detector else '-'}",
                f"style: {run.scorer.style.name if run.scorer.style else '-'}",
            ],
            "revision model": run.model_label,
            "prompts": f"{REVISE_PROMPT}, {SUBJECT_PROMPT}",
            "gate": json.dumps(gate_cfg.as_json()),
            "config": json.dumps(cfg.model_dump()),
            "job table": run.jobs_label,
            "code": code,
        },
        tables=tables,
        summary={
            "shots": n,
            "storyboards": len(records),
            "passed_first": first_pass,
            "passed_final": final_pass,
            "failed_first": len(failed_first),
            "retried": len(retried),
            "fixed_by_revision": fixed,
            "best_failing": best_failing,
            "no_keyframe": none,
            "failure_kinds_first": dict(kinds),
            "first_candidates": len(first_cands),
            "generated": generated,
            "revision_calls": revisions,
            "seconds_per_image_median": statistics.median(seconds) if seconds else None,
            "wall_s": wall,
            "phases_s": phases,
            "trajectory_held": traj_ok,
            "cases": chosen_ids,
            "excluded": excluded,
        },
        cases=records,
        notes=[
            "The gate's thresholds are uncalibrated defaults and the scorers are models "
            "judging another model's images; nothing here is a human judgement (that needs the "
            "hand labels).",
            "Storyboards come from the storyboard eval report (qwen3:8b), including ones whose "
            "continuity check did not pass; shots name characters loosely, and names without "
            "a bible entry are extras: neither conditioned on nor scored.",
            "Identity is scored against two reference portraits the candidate was not "
            "conditioned on (the first portrait is the FLUX.2 reference image).",
        ],
    )
