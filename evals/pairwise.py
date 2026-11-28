"""Pairwise comparison of keyframe pipeline versions by the VLM judge, and Bradley-Terry.

::

    # build the comparison set from the keyframes eval's images (once; the image store
    # is a scratch folder, see "Images" below)
    uv run python -m evals.pairwise build --pool POOL.json
    # judge the pairs without a stored verdict (media extra, GPU), then report
    python -m evals.run pairwise --vlm-run
    # report from the stored verdicts only
    uv run python -m evals.run pairwise

Versions (existing images only, nothing generated)
--------------------------------------------------
Per shot of the keyframes eval run of 2026-11-27 16:58 (``evals/reports/keyframes-ollama-
qwen3-8b-2026-11-27.json``: 7 briefs, 50 shots, 2 candidates per attempt, at most 2
attempts), three pipeline versions, each the keyframe it would have kept:

* **A, no gate**: the first candidate of attempt 1.
* **B, aesthetic ranking, no gate**: the attempt-1 candidate with the higher LAION
  aesthetic score (as stored when it was scored). Without a gate there are no retries.
* **C, the gate**: the keyframe the gate accepted after its retries (the best passing
  candidate, else the best failing one).

Two versions often keep the same image; such a pair is **not a comparison** (no win, no
tie) and is counted separately. The same image pair met twice in one shot (B and C keep
the same image, both compared with A) is judged once and counts for both version pairs.

Judging
-------
The VLM (:mod:`studio.scoring.vlm`) sees the shot's storyboard prompt (attempt 1's; the
gate's revised prompts are the pipeline's, not the shot's intent), one reference picture
per character, and the two images as A and B: never which version an image comes from.
Every pair is asked in both orders (two real model calls). The outcome: the image both
orders picked wins; when the orders disagree, each order picked the image in the same
position, a position-driven answer with no evidence of a preference: it counts as a
**tie** (half a win each, the usual ties-as-half-wins extension of Bradley-Terry); the
fit without ties is shown next to it. An unparseable reply leaves the pair out (counted).

Bradley-Terry
-------------
:func:`bradley_terry` fits strengths by the MM (Zermelo / Hunter 2004) iteration. The
maximum-likelihood estimate is finite only when the "beat or tied" graph is strongly
connected; a version with no wins or no losses has none, and versions in different
components of the comparison graph cannot be put on one scale: both are reported as such,
never papered over. The intervals come from :func:`bootstrap_bt`, which resamples whole
briefs (with replacement) and refits a regularised estimate (one virtual tie per pair of
versions, so every resample has a finite fit); the regularised point estimate is shown
with them, the plain MLE beside it.

The VLM is itself uncalibrated until the hand labels exist (:mod:`evals.vlm_judge`):
these are the VLM's preferences, not human ones.

Images
------
The candidates live in the keyframes eval's image store (a scratch folder that does not
survive a reboot). ``build`` copies every image the set needs to
``data/keyframe-pairwise/<sha256>.png`` (git-ignored; override with
``SHOWRUNNER_PAIRWISE_IMAGES``) and writes ``evals/datasets/keyframe-pairwise/
manifest.json`` (committed). The verdicts are ``vlm-verdicts.jsonl`` beside it (one line
per model call, keyed by shot, the two images in order, the model id, the rubric hash
and the inputs), so the report reproduces without the images.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from evals.report import REPORTS_DIR, ROOT, EvalReport, Table, source_hash
from evals.vlm_judge import DEFAULT_MODEL_ID, NoVerdicts, read_image, wilson
from studio.scoring.vlm import RUBRIC_HASH, Call, CharacterRef, PairVerdict, VlmJudge

__all__ = [
    "BOOTSTRAP_REPS",
    "IMAGES_DIR",
    "MANIFEST_PATH",
    "PSEUDO_TIES",
    "VERDICTS_PATH",
    "BTFit",
    "Comparison",
    "PairShot",
    "PairwiseSet",
    "bootstrap_bt",
    "bradley_terry",
    "build_set",
    "comparisons",
    "judge_pairs",
    "load_pair_calls",
    "pairwise_report",
    "run_pairwise",
]

PAIRWISE_DIR = ROOT / "evals" / "datasets" / "keyframe-pairwise"
MANIFEST_PATH = PAIRWISE_DIR / "manifest.json"
VERDICTS_PATH = PAIRWISE_DIR / "vlm-verdicts.jsonl"
IMAGES_ENV = "SHOWRUNNER_PAIRWISE_IMAGES"
IMAGES_DIR = ROOT / "data" / "keyframe-pairwise"
KEYFRAMES_REPORT = REPORTS_DIR / "keyframes-ollama-qwen3-8b-2026-11-27.json"
BOOTSTRAP_REPS = 2000
PSEUDO_TIES = 1.0
"""Virtual ties per pair of versions in the regularised fit (and the bootstrap)."""
VERSIONS = {
    "A": "no gate: the first candidate of attempt 1",
    "B": "aesthetic ranking, no gate: the attempt-1 candidate with the higher aesthetic score",
    "C": "the gate: the keyframe it accepted after its retries",
}
CODE = ("evals/pairwise.py", "evals/vlm_judge.py", "studio/scoring/vlm.py")


def images_dir() -> Path:
    env = os.environ.get(IMAGES_ENV)
    return Path(env) if env else IMAGES_DIR


# =========================================================================== the set


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PairCharacter(_Model):
    name: str
    reference: str
    """The one reference image the judge sees (conditioning image, else the first)."""


class PairVersion(_Model):
    digest: str
    attempt: int
    candidate: int | None
    aesthetic: float
    gate_passed: bool
    """The stored gate verdict of this candidate (for the report only; never shown to
    the judge)."""


class PairShot(_Model):
    case: str
    shot: str
    prompt: str
    """The shot's storyboard image prompt (attempt 1)."""
    characters: list[PairCharacter]
    versions: dict[str, PairVersion]

    @property
    def key(self) -> str:
        return f"{self.case}/{self.shot}"


class PairwiseSet(_Model):
    name: str = "keyframe-pairwise"
    version: int = 1
    created: str
    source: dict[str, Any]
    versions: dict[str, str]
    shots: list[PairShot]

    def all_digests(self) -> list[str]:
        out = []
        for s in self.shots:
            out += [v.digest for v in s.versions.values()] + [c.reference for c in s.characters]
        return list(dict.fromkeys(out))


def load_set(path: Path = MANIFEST_PATH) -> PairwiseSet:
    return PairwiseSet.model_validate_json(path.read_text(encoding="utf-8"))


def _blob(root: Path, digest: str) -> Path:
    return root / "sha256" / digest[:2] / digest


def build_set(
    pool_path: Path,
    report_path: Path = KEYFRAMES_REPORT,
    *,
    out: Path = MANIFEST_PATH,
    images: Path | None = None,
) -> PairwiseSet:
    """The comparison set from the label set's candidate pool (``evals.labelset_build
    pool``/``rescore`` output: every scored candidate with its store, shot, attempt and
    candidate index) and the keyframes eval report (each shot's accepted keyframe);
    copies the images (sha256-checked) and writes the manifest."""
    pool = json.loads(pool_path.read_text())["pool"]
    report = json.loads(report_path.read_text())
    by_digest = {p["digest"]: p for p in pool}
    root_dir = images or images_dir()
    root_dir.mkdir(parents=True, exist_ok=True)
    shots: list[PairShot] = []
    sources: dict[str, Path] = {}
    for case in report["cases"]:
        for s in case["shots"]:
            first = [
                p
                for p in pool
                if p["source"]["kind"] == "eval"
                and p["source"]["group"] == case["id"]
                and p["source"]["shot"] == s["id"]
                and p["source"]["attempt"] == 1
                and p["source"]["candidate"] is not None
            ]
            idx = sorted(p["source"]["candidate"] for p in first)
            if idx != [0, 1]:
                raise ValueError(f"{case['id']}/{s['id']}: attempt-1 candidates {idx}, not [0, 1]")
            if {p["prompt"] for p in first} != {s["prompts"][0]}:
                raise ValueError(
                    f"{case['id']}/{s['id']}: attempt-1 prompt differs from the report"
                )
            accepted = by_digest.get(s["accepted"])
            if accepted is None:
                raise ValueError(f"{case['id']}/{s['id']}: accepted keyframe not in the pool")
            if s["accepted_attempt"] == 1 and accepted not in first:
                raise ValueError(
                    f"{case['id']}/{s['id']}: accepted on attempt 1 but not a candidate"
                )

            def version(p: Mapping[str, Any]) -> PairVersion:
                return PairVersion(
                    digest=p["digest"],
                    attempt=p["source"]["attempt"],
                    candidate=p["source"]["candidate"],
                    aesthetic=float(p["stored"]["scores"]["aesthetic"]),
                    gate_passed=bool(p["stored"]["passed"]),
                )

            a = next(p for p in first if p["source"]["candidate"] == 0)
            b = max(
                first, key=lambda p: (p["stored"]["scores"]["aesthetic"], -p["source"]["candidate"])
            )
            chars = [
                PairCharacter(name=c["name"], reference=c["conditioning"] or c["references"][0])
                for c in a["characters"]
            ]
            for p in (*first, accepted):
                sources[p["digest"]] = Path(p["root"])
            for c in chars:
                sources.setdefault(c.reference, Path(a["root"]))
            shots.append(
                PairShot(
                    case=case["id"],
                    shot=s["id"],
                    prompt=s["prompts"][0],
                    characters=chars,
                    versions={"A": version(a), "B": version(b), "C": version(accepted)},
                )
            )
    for digest, root in sources.items():
        dest = root_dir / f"{digest}.png"
        if not dest.exists():
            shutil.copyfile(_blob(root, digest), dest)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{dest}: bytes do not match the digest")
    out_set = PairwiseSet(
        created=datetime.now(UTC).strftime("%Y-%m-%d"),
        source={
            "keyframes_report": str(report_path.relative_to(ROOT)),
            "report_date": report["stamp"]["date"],
            "pool": "evals.labelset_build pool + rescore output (scratch)",
            "store": sorted({str(p.relative_to(p.parents[2])) for p in sources.values()}),
        },
        versions=VERSIONS,
        shots=shots,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(out_set.model_dump_json(indent=1) + "\n", encoding="utf-8")
    return out_set


# =========================================================================== verdicts


def _inputs(shot: PairShot) -> str:
    payload = {
        "prompt": shot.prompt,
        "references": [[c.name, c.reference] for c in shot.characters],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


CallKey = tuple[str, str, str]
"""(shot key, digest shown as A, digest shown as B)."""


def load_pair_calls(
    path: Path, pset: PairwiseSet, *, model: str = DEFAULT_MODEL_ID, rubric: str = RUBRIC_HASH
) -> dict[CallKey, Call]:
    """The stored calls for this model, rubric and each shot's current inputs (latest
    line per key)."""
    if not path.exists():
        return {}
    shots = {s.key: s for s in pset.shots}
    out: dict[CallKey, Call] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            d = json.loads(line)
            key = (d["shot"], d["first"], d["second"])
            call = Call.from_json(d["call"])
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}:{n}: not a stored pair call: {exc}") from exc
        shot = shots.get(d["shot"])
        if shot is None or d["model"] != model or d["rubric"] != rubric:
            continue
        if d["inputs"] != _inputs(shot):
            continue
        out[key] = call
    return out


def _append(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def image_pairs(shot: PairShot) -> list[tuple[str, str]]:
    """The distinct image pairs of a shot's versions (sorted digests), each once."""
    pairs = set()
    for v, w in combinations(sorted(shot.versions), 2):
        x, y = shot.versions[v].digest, shot.versions[w].digest
        if x != y:
            pairs.add((min(x, y), max(x, y)))
    return sorted(pairs)


def judge_pairs(
    judge: VlmJudge,
    pset: PairwiseSet,
    *,
    path: Path = VERDICTS_PATH,
    images: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> int:
    """Ask every missing order of every distinct image pair; returns the calls made."""
    root = images or images_dir()
    model = judge.model.model_id
    done = load_pair_calls(path, pset, model=model)
    made = 0
    for shot in pset.shots:
        chars = [CharacterRef(c.name, read_image(root, c.reference)) for c in shot.characters]
        for x, y in image_pairs(shot):
            for order, first, second in (("x-first", x, y), ("y-first", y, x)):
                if (shot.key, first, second) in done:
                    continue
                call = judge.pair_call(
                    shot.prompt,
                    read_image(root, first),
                    read_image(root, second),
                    chars,
                    order,  # type: ignore[arg-type]
                )
                _append(
                    path,
                    {
                        "shot": shot.key,
                        "first": first,
                        "second": second,
                        "model": model,
                        "rubric": RUBRIC_HASH,
                        "inputs": _inputs(shot),
                        "at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "call": call.as_json(),
                    },
                )
                made += 1
        if progress is not None:
            progress(f"pairwise: {shot.key} done ({made} calls so far)")
    return made


# =========================================================================== comparisons


@dataclass(frozen=True)
class Comparison:
    group: str
    """The brief (bootstrap unit)."""
    shot: str
    i: str
    j: str
    result: Literal["i", "j", "tie"]


@dataclass
class ComparisonTable:
    comparisons: list[Comparison] = field(default_factory=list)
    identical: Counter[tuple[str, str]] = field(default_factory=Counter)
    unparseable: Counter[tuple[str, str]] = field(default_factory=Counter)
    missing: Counter[tuple[str, str]] = field(default_factory=Counter)
    verdicts: list[tuple[PairShot, str, str, PairVerdict]] = field(default_factory=list)
    """Every judged distinct image pair once: (shot, x, y, verdict)."""


def comparisons(pset: PairwiseSet, calls: Mapping[CallKey, Call]) -> ComparisonTable:
    """Per shot and pair of versions: identical (not a comparison), missing verdict,
    unparseable, or a comparison with its outcome."""
    t = ComparisonTable()
    for shot in pset.shots:
        verdicts: dict[tuple[str, str], PairVerdict] = {}
        for x, y in image_pairs(shot):
            a, b = calls.get((shot.key, x, y)), calls.get((shot.key, y, x))
            if a is not None and b is not None:
                verdicts[(x, y)] = PairVerdict(a, b)
                t.verdicts.append((shot, x, y, verdicts[(x, y)]))
        for v, w in combinations(sorted(shot.versions), 2):
            dv, dw = shot.versions[v].digest, shot.versions[w].digest
            if dv == dw:
                t.identical[(v, w)] += 1
                continue
            x, y = min(dv, dw), max(dv, dw)
            pv = verdicts.get((x, y))
            if pv is None:
                t.missing[(v, w)] += 1
                continue
            out = pv.outcome
            if out == "unparseable":
                t.unparseable[(v, w)] += 1
                continue
            winner = None if out == "tie" else (x if out == "x" else y)
            result: Literal["i", "j", "tie"] = (
                "tie" if winner is None else ("i" if winner == dv else "j")
            )
            t.comparisons.append(Comparison(shot.case, shot.key, v, w, result))
    return t


# =========================================================================== Bradley-Terry


@dataclass(frozen=True)
class BTFit:
    status: Literal["ok", "not-converged", "no-finite-mle", "disconnected"]
    log_strength: dict[str, float] | None
    """Natural-log strengths, geometric mean 1 (sum 0); None unless ``ok``."""
    detail: str = ""
    iterations: int = 0
    components: tuple[tuple[str, ...], ...] = ()

    def win_probability(self, i: str, j: str) -> float:
        if self.log_strength is None:
            return math.nan
        return 1.0 / (1.0 + math.exp(self.log_strength[j] - self.log_strength[i]))


def _reach(start: str, edges: Mapping[str, set[str]]) -> set[str]:
    seen, stack = {start}, [start]
    while stack:
        for n in edges[stack.pop()]:
            if n not in seen:
                seen.add(n)
                stack.append(n)
    return seen


def bradley_terry(
    players: Sequence[str],
    comps: Sequence[Comparison],
    *,
    pseudo_ties: float = 0.0,
    tol: float = 1e-10,
    max_iter: int = 100_000,
) -> BTFit:
    """Bradley-Terry strengths by MM iteration; a tie is half a win for each side;
    ``pseudo_ties`` virtual ties are added between every pair of players (0: the plain
    MLE). Reports a disconnected comparison graph and a missing finite MLE instead of
    fitting them."""
    players = list(players)
    n: dict[tuple[str, str], float] = defaultdict(float)
    w: dict[tuple[str, str], float] = defaultdict(float)  # w[i, j]: i's win weight over j
    for c in comps:
        n[(c.i, c.j)] += 1
        n[(c.j, c.i)] += 1
        w[(c.i, c.j)] += {"i": 1.0, "j": 0.0, "tie": 0.5}[c.result]
        w[(c.j, c.i)] += {"i": 0.0, "j": 1.0, "tie": 0.5}[c.result]
    if pseudo_ties > 0:
        for i, j in combinations(players, 2):
            for a, b in ((i, j), (j, i)):
                n[(a, b)] += pseudo_ties
                w[(a, b)] += pseudo_ties / 2
    undirected = {p: {q for q in players if q != p and n[(p, q)] > 0} for p in players}
    components: list[tuple[str, ...]] = []
    left = list(players)
    while left:
        comp = _reach(left[0], undirected)
        components.append(tuple(p for p in players if p in comp))
        left = [p for p in left if p not in comp]
    if len(components) > 1:
        return BTFit(
            "disconnected",
            None,
            "versions in different components were never compared, directly or through "
            "others: no common scale; components " + " | ".join(", ".join(c) for c in components),
            components=tuple(components),
        )
    beat = {p: {q for q in players if q != p and w[(p, q)] > 0} for p in players}
    if any(_reach(p, beat) != set(players) for p in players):
        wins = {p: sum(w[(p, q)] for q in players if q != p) for p in players}
        losses = {p: sum(w[(q, p)] for q in players if q != p) for p in players}
        no_w = [p for p in players if wins[p] == 0]
        no_l = [p for p in players if losses[p] == 0]
        parts = []
        if no_w:
            parts.append(f"no wins or ties: {', '.join(no_w)} (strength -> 0)")
        if no_l:
            parts.append(f"never beaten or tied: {', '.join(no_l)} (strength -> infinity)")
        if not parts:
            parts.append("a group of versions never lost to the rest")
        return BTFit("no-finite-mle", None, "; ".join(parts), components=tuple(components))
    wins = {p: sum(w[(p, q)] for q in players if q != p) for p in players}
    p_ = dict.fromkeys(players, 1.0)
    iterations = 0
    delta = math.inf
    while iterations < max_iter:
        iterations += 1
        new = {
            i: wins[i] / sum(n[(i, j)] / (p_[i] + p_[j]) for j in players if j != i and n[(i, j)])
            for i in players
        }
        g = math.exp(sum(math.log(v) for v in new.values()) / len(new))
        new = {k: v / g for k, v in new.items()}
        delta = max(abs(math.log(new[k]) - math.log(p_[k])) for k in players)
        p_ = new
        if delta < tol:
            break
    else:
        return BTFit(
            "not-converged",
            None,
            f"no convergence to {tol:g} in {max_iter} iterations (last change {delta:.2e})",
            iterations=iterations,
            components=tuple(components),
        )
    return BTFit(
        "ok",
        {k: math.log(v) for k, v in p_.items()},
        iterations=iterations,
        components=tuple(components),
    )


def bootstrap_bt(
    players: Sequence[str],
    comps: Sequence[Comparison],
    *,
    reference: str,
    reps: int = BOOTSTRAP_REPS,
    pseudo_ties: float = PSEUDO_TIES,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """95% percentile intervals of each version's log-strength minus ``reference``'s,
    over resamples of whole groups (briefs) with replacement, each refitted with
    ``pseudo_ties`` (so every resample has a finite fit)."""
    by_group: dict[str, list[Comparison]] = defaultdict(list)
    for c in comps:
        by_group[c.group].append(c)
    names = sorted(by_group)
    if not names:
        return {p: (math.nan, math.nan) for p in players}
    rng = random.Random(seed)
    values: dict[str, list[float]] = {p: [] for p in players}
    for _ in range(reps):
        sample = [c for g in rng.choices(names, k=len(names)) for c in by_group[g]]
        fit = bradley_terry(players, sample, pseudo_ties=pseudo_ties)
        if fit.log_strength is None:
            continue
        for p in players:
            values[p].append(fit.log_strength[p] - fit.log_strength[reference])
    out = {}
    for p, vs in values.items():
        vs.sort()
        out[p] = (
            (vs[int(0.025 * (len(vs) - 1))], vs[math.ceil(0.975 * (len(vs) - 1))])
            if vs
            else (math.nan, math.nan)
        )
    return out


# =========================================================================== report


def _shown(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _pct(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else "0/0"


def _f(x: float, d: int = 2) -> str:
    return "n/a" if math.isnan(x) else f"{x:+.{d}f}" if d else f"{x:.0f}"


def pairwise_report(
    pset: PairwiseSet,
    calls: Mapping[CallKey, Call],
    *,
    model: str = DEFAULT_MODEL_ID,
    made_now: int = 0,
    verdicts_path: Path = VERDICTS_PATH,
    reps: int = BOOTSTRAP_REPS,
) -> EvalReport:
    players = sorted(pset.versions)
    t = comparisons(pset, calls)
    cases = sorted({s.case for s in pset.shots})
    tables: list[Table] = []
    summary: dict[str, Any] = {
        "shots": len(pset.shots),
        "briefs": len(cases),
        "model": model,
        "rubric": RUBRIC_HASH,
    }
    # ---- versions
    same = Counter(len({s.versions[v].digest for v in players}) for s in pset.shots)
    rows = [
        [
            v,
            pset.versions[v],
            _pct(sum(s.versions[v].gate_passed for s in pset.shots), len(pset.shots)),
        ]
        for v in players
    ]
    tables.append(
        Table(
            "Versions compared",
            ["version", "keeps", "kept keyframe passed the gate (stored verdict)"],
            rows,
            note=(
                f"Denominator: {len(pset.shots)} shots in {len(cases)} briefs (the keyframes "
                f"eval of {pset.source.get('report_date', '?')}). Distinct keyframes per "
                f"shot across the three versions: "
                + ", ".join(f"{k} distinct in {v} shots" for k, v in sorted(same.items()))
                + ". The gate column is context for the reader; the judge never sees it."
            ),
        )
    )
    summary["distinct_per_shot"] = {str(k): v for k, v in same.items()}
    # ---- results per version pair
    rows = []
    per_pair: dict[str, Any] = {}
    for v, w in combinations(players, 2):
        cs = [c for c in t.comparisons if (c.i, c.j) == (v, w)]
        r = Counter(c.result for c in cs)
        rows.append(
            [
                f"{v} vs {w}",
                str(len(pset.shots)),
                str(t.identical[(v, w)]),
                str(t.missing[(v, w)]),
                str(t.unparseable[(v, w)]),
                str(len(cs)),
                str(r["i"]),
                str(r["j"]),
                str(r["tie"]),
            ]
        )
        per_pair[f"{v}-{w}"] = {
            "identical": t.identical[(v, w)],
            "missing": t.missing[(v, w)],
            "unparseable": t.unparseable[(v, w)],
            "comparisons": len(cs),
            "wins_first": r["i"],
            "wins_second": r["j"],
            "ties": r["tie"],
        }
    summary["pairs"] = per_pair
    tables.append(
        Table(
            "Pairwise outcomes per pair of versions",
            [
                "pair",
                "shots",
                "same image (not compared)",
                "no verdict",
                "unparseable",
                "comparisons",
                "first wins",
                "second wins",
                "tie (orders disagree)",
            ],
            rows,
            note=(
                "A comparison: the two versions kept different images and both orders of "
                "the VLM's question parsed. A win: both orders picked that image. A tie: "
                "the orders disagree (each picked the image in the same position), counted "
                "as half a win each in the Bradley-Terry fit. Where two versions keep the "
                "same image no comparison exists."
            ),
        )
    )
    # ---- order swap
    order_calls = [c for (_, _, _, pv) in t.verdicts for c in (pv.x_first, pv.y_first)]
    parsed = [c for c in order_calls if c.answer is not None]
    first = sum(c.answer == "a" for c in parsed)
    both = [pv for (_, _, _, pv) in t.verdicts if pv.outcome != "unparseable"]
    flips = sum(pv.outcome == "tie" for pv in both)
    lo, hi = wilson(first, len(parsed))
    flo, fhi = wilson(flips, len(both))
    rows = [
        ["distinct image pairs judged (both orders asked)", str(len(t.verdicts))],
        ["model calls / unparseable", f"{len(order_calls)} / {len(order_calls) - len(parsed)}"],
        [
            "first position (A) picked",
            f"{_pct(first, len(parsed))}, 95% CI {_f(100 * lo, 0)}-{_f(100 * hi, 0)}%",
        ],
        [
            "flip rate (orders disagree)",
            f"{_pct(flips, len(both))}, 95% CI {_f(100 * flo, 0)}-{_f(100 * fhi, 0)}%",
        ],
    ]
    p_first = [c.probs["a"] for c in order_calls if c.probs is not None]
    if p_first:
        rows.append(
            [
                "P(first position) from the first reply token, mean over calls",
                f"{sum(p_first) / len(p_first):.3f} (n={len(p_first)})",
            ]
        )
    first_rate = first / len(parsed) if parsed else math.nan
    position_driven = bool(parsed) and (first_rate >= 0.9 or first_rate <= 0.1)
    summary["position_driven"] = position_driven
    summary["order_swap"] = {
        "pairs": len(t.verdicts),
        "calls": len(order_calls),
        "parsed": len(parsed),
        "first_picked": first,
        "both_parsed": len(both),
        "flips": flips,
    }
    tables.append(
        Table(
            "Order-swap check (image A vs image B)",
            ["measure", "value"],
            rows,
            note=(
                "Each distinct image pair is asked twice, as two real model calls with the "
                "images in both positions. First-position rate: out of the parsed calls "
                "(50% = no position preference). Flip rate: out of the pairs whose two "
                "replies both parsed; a flip is a pair where the judge picked by position. "
                "Wilson intervals treat calls / pairs as independent (they are not quite: "
                "pairs share briefs)."
            ),
        )
    )
    # ---- graded, position-averaged preference
    rows = []
    graded: dict[str, Any] = {}
    for v, w in combinations(players, 2):
        vals = []
        for shot, x, y, pv in t.verdicts:
            dv, dw = shot.versions[v].digest, shot.versions[w].digest
            if {dv, dw} != {x, y} or pv.x_first.probs is None or pv.y_first.probs is None:
                continue
            # x's probability shown first (A) and shown second (B), averaged
            p_x = (pv.x_first.probs["a"] + pv.y_first.probs["b"]) / 2
            vals.append(p_x if dw == x else 1 - p_x)  # P(w's image is better)
        graded[f"{v}-{w}"] = {
            "n": len(vals),
            "mean_p_second": sum(vals) / len(vals) if vals else None,
            "second_above_half": sum(q > 0.5 for q in vals),
        }
        rows.append(
            [
                f"{v} vs {w}",
                str(len(vals)),
                "n/a" if not vals else f"{sum(vals) / len(vals):.3f}",
                _pct(sum(q > 0.5 for q in vals), len(vals)),
            ]
        )
    summary["graded"] = graded
    if any(g["n"] for g in graded.values()):
        tables.append(
            Table(
                "Graded preference, position-averaged",
                ["pair", "comparisons with probabilities",
                 "mean P(second version's image is better)", "second version's image above 0.5"],
                rows,
                note=(
                    "Per comparison: P(image) = the mean of its first-token probability when "
                    "shown first and when shown second (renormalised over A / B), which "
                    "cancels a constant position preference. 0.5: no preference. Same "
                    "comparisons as above (identical images excluded)."
                ),
            )
        )  # fmt: skip
    # ---- Bradley-Terry
    ref = "A"
    mle = bradley_terry(players, t.comparisons)
    reg = bradley_terry(players, t.comparisons, pseudo_ties=PSEUDO_TIES)
    ci = bootstrap_bt(players, t.comparisons, reference=ref, reps=reps)
    no_ties = [c for c in t.comparisons if c.result != "tie"]
    mle_nt = bradley_terry(players, no_ties)
    reg_nt = bradley_terry(players, no_ties, pseudo_ties=PSEUDO_TIES)
    ci_nt = bootstrap_bt(players, no_ties, reference=ref, reps=reps)

    def rel(fit: BTFit, p: str) -> float:
        return math.nan if fit.log_strength is None else fit.log_strength[p] - fit.log_strength[ref]

    rows = []
    for p in players:
        rows.append(
            [
                p,
                _f(rel(mle, p)) if mle.status == "ok" else f"none ({mle.status})",
                f"{_f(rel(reg, p))} [{_f(ci[p][0])}, {_f(ci[p][1])}]",
                "-" if p == ref else f"{reg.win_probability(p, ref):.2f}",
                "n/a (no decisive comparison)"
                if not no_ties
                else _f(rel(mle_nt, p))
                if mle_nt.status == "ok"
                else f"none ({mle_nt.status})",
                "n/a (no decisive comparison)"
                if not no_ties
                else f"{_f(rel(reg_nt, p))} [{_f(ci_nt[p][0])}, {_f(ci_nt[p][1])}]",
            ]
        )
    groups_with = len({c.group for c in t.comparisons})
    by_shot = {s.key: s for s in pset.shots}
    image_keys = [
        (
            c.shot,
            *sorted((by_shot[c.shot].versions[c.i].digest, by_shot[c.shot].versions[c.j].digest)),
        )
        for c in t.comparisons
    ]
    copies = len(image_keys) - len(set(image_keys))
    summary["bradley_terry"] = {
        "reference": ref,
        "mle": {
            "status": mle.status,
            "detail": mle.detail,
            "rel": {p: rel(mle, p) for p in players},
        },
        "regularised": {
            "pseudo_ties": PSEUDO_TIES,
            "rel": {p: rel(reg, p) for p in players},
            "ci": {p: list(ci[p]) for p in players},
        },
        "without_ties": {
            "mle_status": mle_nt.status,
            "rel": {p: rel(reg_nt, p) for p in players},
            "ci": {p: list(ci_nt[p]) for p in players},
            "n": len(no_ties),
        },
        "comparisons": len(t.comparisons),
        "repeated_image_pairs": copies,
        "briefs_with_comparisons": groups_with,
    }
    tables.append(
        Table(
            "Bradley-Terry strengths (log scale, version A = 0)",
            [
                "version",
                "MLE",
                f"regularised [95% CI, {reps} brief resamples]",
                "P(beats A), regularised",
                "MLE without ties",
                "regularised without ties [95% CI]",
            ],
            rows,
            note=(
                f"Fitted on {len(t.comparisons)} comparisons ({len(no_ties)} without ties; "
                f"{copies} of them repeat another comparison's image pair in the same shot, "
                "where two versions keep the same image, so the effective number of "
                f"independent judgements is {len(t.comparisons) - copies}) "
                f"from {groups_with} of {len(cases)} briefs. MLE: the plain maximum-"
                "likelihood fit (MM iteration), or why it has no finite value"
                + (f" ({mle.detail})" if mle.detail else "")
                + f". Regularised: {PSEUDO_TIES:g} virtual tie per pair of versions, which "
                "pulls strengths toward equal and always has a finite fit; the intervals "
                "resample whole briefs with replacement and refit it (comparisons within a "
                "brief are not independent). With so few briefs the intervals are wide and "
                "the percentile bootstrap is rough. Positive: preferred to A by the VLM."
                + (
                    " WARNING: the judge picked one position in at least 90% of its calls, so "
                    "nearly every comparison is a position tie: strengths near 0 here mean "
                    "the judge did not tell the images apart, NOT that the versions are equal."
                    if position_driven
                    else ""
                )
            ),
        )
    )
    cases_out = [
        {
            "shot": shot.key,
            "x": x,
            "y": y,
            "versions_x": [v for v in players if shot.versions[v].digest == x],
            "versions_y": [v for v in players if shot.versions[v].digest == y],
            "outcome": pv.outcome,
            "x_first": pv.x_first.as_json(),
            "y_first": pv.y_first.as_json(),
        }
        for shot, x, y, pv in t.verdicts
    ]
    notes = [
        *(
            [
                "POSITION-DRIVEN: the judge picked the "
                f"{'first' if first_rate >= 0.9 else 'second'} "
                f"image in {_pct(first, len(parsed))} of its parsed calls; its A/B answers do not "
                "compare the images, and the Bradley-Terry table is made of position ties."
            ]
            if position_driven
            else []
        ),
        "The VLM judge is uncalibrated until the hand labels exist (python -m evals.run "
        "judges adds its kappa then): these are a 1B VLM's preferences, not human ones.",
        f"Scale: {len(cases)} briefs ({len(pset.shots)} shots), below the plan's ~15 briefs: "
        "the keyframes eval ran 7 briefs; the label-set pool's pipeline runs have no "
        "recorded per-shot version history to rebuild A / B / C from.",
        "Images: existing candidates of the keyframes eval only; nothing was generated. "
        f"Verdicts: {_shown(verdicts_path)} ({made_now} calls made in this run, "
        "the others read from the file, made by an earlier --vlm-run).",
        "The judge sees the shot's attempt-1 prompt, the character names, one reference "
        "picture per character and the two images as A / B; never the versions, scores or "
        "gate verdicts.",
    ]
    return EvalReport(
        eval="pairwise",
        title=f"Pairwise keyframe versions by the VLM judge, Bradley-Terry: {model.split('@')[0]}",
        subject=model.split("@")[0],
        stamp={
            "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "set": f"{pset.name} v{pset.version} ({len(pset.shots)} shots, {len(cases)} "
            f"briefs; from {pset.source.get('keyframes_report')})",
            "model": model,
            "rubric": f"{RUBRIC_HASH} (studio/scoring/vlm.py RUBRIC)",
            "code": source_hash(CODE),
        },
        tables=tables,
        summary=summary,
        cases=cases_out,
        notes=notes,
    )


def run_pairwise(
    *,
    run_model: bool = False,
    manifest: Path = MANIFEST_PATH,
    verdicts_path: Path = VERDICTS_PATH,
    model: Any = None,
    progress: Callable[[str], None] | None = print,
) -> EvalReport:
    pset = load_set(manifest)
    model_id = DEFAULT_MODEL_ID if model is None else model.model_id
    made = 0
    if run_model:
        if model is None:
            from studio.scoring.vlm import InternVLModel

            model = InternVLModel("cuda")
        made = judge_pairs(VlmJudge(model), pset, path=verdicts_path, progress=progress)
    calls = load_pair_calls(verdicts_path, pset, model=model_id)
    if not calls:
        raise NoVerdicts(
            f"no stored pairwise verdicts for {model_id} and rubric {RUBRIC_HASH} in "
            f"{verdicts_path}: run with --vlm-run (media extra, GPU)"
        )
    return pairwise_report(pset, calls, model=model_id, made_now=made, verdicts_path=verdicts_path)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m evals.pairwise", description="Pairwise keyframe versions by the VLM judge."
    )
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build the comparison set and copy its images")
    b.add_argument("--pool", type=Path, required=True, help="evals.labelset_build rescore output")
    b.add_argument("--report", type=Path, default=KEYFRAMES_REPORT)
    b.add_argument("--images", type=Path, default=None)
    args = p.parse_args(argv)
    pset = build_set(args.pool, args.report, images=args.images)
    pairs = sum(len(image_pairs(s)) for s in pset.shots)
    print(
        f"{len(pset.shots)} shots, {pairs} distinct image pairs, {len(pset.all_digests())} images"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
