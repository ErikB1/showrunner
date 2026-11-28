"""How the keyframe label set (:mod:`evals.labelset`) was built: pool, re-scoring, strata.

Three steps, run once to build the set; kept so the set's sampling can be read
and repeated while the source folders exist::

    # 1. the pool: every scored keyframe candidate in the source folders (no GPU)
    uv run python -m evals.labelset_build pool --scratch DIR --out pool.json
    # 2. re-score the pool with today's scorers (media extra, GPU, a few minutes)
    python -m evals.labelset_build rescore --pool pool.json --out pool-current.json
    # 3. draw the strata, copy the images, write the manifest
    uv run python -m evals.labelset_build select --pool pool-current.json

Sources
-------
The keyframes eval's image store (``batch-a/eval-images``: every eval run of 2026-11-27 on
the brief dataset's storyboards, both identity eras) and the folders of the earlier
pipeline runs (``SOURCE_RUNS``), plus ``runs/`` in the repository. A candidate
is a scored image: its manifest's ``scores`` annotation (the last scoring of it). For the
eval store the shot comes from the seed (``seed_of("keyframe", shot, request, attempt,
i)``) or, for the earliest runs whose seed rule differed, from the image prompt (then
attempt 1, index unknown); for runs from the ledger's labels (keyframes pass 1 only:
pass 2 is the job table's replay of the same images).

Re-scoring
----------
Each pool image is scored again with the current stack (:func:`rescore`) against the
same references; the detector query is the newest one the pipeline gave the same
character of the same storyboard (the eval runs after the query fix), else the stored
one. Alongside: the image's alignment to every other shot prompt of its storyboard (the
relative-alignment features). The score annotations go nowhere (the source stores are
read only).

Strata
------
Strata are (identity era of the stored scores) x (the current gate's outcome on the
re-scored candidate: pass / alignment fails / identity fails / both fail; style fails
are counted with the check that also failed, or alone as ``fail-style``). Quotas per
era are :data:`QUOTAS` (a stratum with fewer candidates gives its whole pool, and the
rest moves to the pass stratum). Inside a stratum candidates are drawn round-robin over
(story group, subject kind, shot scale) cells, one candidate per shot attempt first, in
a seeded random order, with at most :data:`GROUP_CAP` items per story group overall.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from evals.labelset import (
    MANIFEST_PATH,
    CurrentScores,
    ItemCharacter,
    ItemSource,
    LabelItem,
    LabelSet,
    StoredScores,
    images_dir,
    item_id,
)
from evals.report import REPORTS_DIR
from studio.scoring import GateConfig, gate
from studio.stages.keyframes import scores_from_json, seed_of

__all__ = [
    "GROUP_CAP",
    "QUOTAS",
    "SOURCE_RUNS",
    "build_pool",
    "classify_kind",
    "classify_scale",
    "current_outcome",
    "draw",
    "main",
    "stored_gate",
]

STORYBOARDS = REPORTS_DIR / "storyboard-ollama-qwen3-8b-2026-11-27.json"
EVAL_STORE = "batch-a/eval-images/artifacts"
SOURCE_RUNS: dict[str, str | None] = {
    # folder (under the scratch dir, or absolute) -> story group (None: the run itself)
    "check-a/runs": "run-lighthouse-keeper",  # same request as check-b
    "check-b/runs": "run-lighthouse-keeper",
    "check-c/live/runs": None,
    "batch-a/live/runs": None,
    "batch-a/live2/runs": None,
    "batch-a/live3/runs": None,
    "batch-b/live/runs": None,
    "batch-c/live1/runs": "run-pip-snowy-forest",  # same request as live2
    "batch-c/live2/runs": "run-pip-snowy-forest",
    "batch-d/live/runs": None,
    str(Path(__file__).resolve().parents[1] / "runs"): None,
}
QUOTAS: dict[str, dict[str, int]] = {
    "siglip2": {"pass": 37, "fail-alignment": 28, "fail-identity": 22, "fail-both": 6,
                "fail-style": 4},
    "dinov2": {"pass": 26, "fail-alignment": 20, "fail-identity": 22, "fail-both": 8,
               "fail-style": 3},
    "none": {"pass": 2, "fail-style": 2},
}  # fmt: skip
GROUP_CAP = 24
SEED = 20261127

_HUMAN = re.compile(
    r"\b(woman|man|boy|girl|child|kid|person|keeper|fisherman|baker|customer|grandma|"
    r"grandmother|lady|teens?|elderly|adult|\d0s)\b",
    re.I,
)
_ANIMAL = re.compile(
    r"\b(fox|cat|dog|owl|bee|frog|tortoise|whale|bird|tabby|rabbit|bear|deer|mouse|"
    r"horse|fish)\b",
    re.I,
)
_OTHER = re.compile(r"\b(piggy bank|robot|necklace|pillow|ghost)\b", re.I)


def classify_kind(name: str, query: str | None, look: str) -> str:
    """human / animal / other, from the name and the detector query, else the look (other
    wins first: a piggy bank is not a pig; a fisherman whose look mentions his dog is
    human)."""
    for text in (f"{name} {query or ''}", look):
        for kind, pattern in (("other", _OTHER), ("animal", _ANIMAL), ("human", _HUMAN)):
            if pattern.search(text):
                return kind
    return "other"


def classify_scale(framing: str | None, prompt: str) -> str:
    """close / medium / wide from the storyboard's framing, else the prompt's words."""
    for text in (framing or "", prompt):
        t = text.lower()
        if re.search(r"close[- ]?up|extreme close|macro", t):
            return "close"
        if re.search(r"\bwide\b|establishing|aerial|long shot|panoram", t):
            return "wide"
        if re.search(r"medium|mid[- ]shot|over[- ]the[- ]shoulder|full[- ]body", t):
            return "medium"
    return "medium"


def stored_gate(era: str) -> GateConfig:
    """The gate configuration the stored scores were gated with: 0.6x on DINOv2 features
    until the identity fix, then the current default (0.8x on SigLIP 2)."""
    return GateConfig(min_character_ratio=0.6) if era == "dinov2" else GateConfig()


def _failures(scores: Mapping[str, Any], cfg: GateConfig) -> list[str]:
    verdict = gate([scores_from_json(scores)], cfg).verdicts[0]
    return sorted({f.check for f in verdict.failures})


def current_outcome(failures: Iterable[str]) -> str:
    """The stratum outcome of a candidate's failed checks (see the module docstring)."""
    f = set(failures)
    a, i = "alignment" in f, bool({"character", "detection"} & f)
    if a and i:
        return "fail-both"
    if a:
        return "fail-alignment"
    if i:
        return "fail-identity"
    return "fail-style" if "style" in f else "pass"


# =========================================================================== pool


def _manifests(root: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for f in glob.glob(str(root / "sha256" / "*" / "*.json")):
        m = json.loads(Path(f).read_text())
        out[m["digest"]] = m
    return out


def _blob(root: Path, digest: str) -> Path:
    return root / "sha256" / digest[:2] / digest


def _box_json(box: Any) -> dict[str, Any] | None:
    if not box:
        return None
    x0, y0, x1, y1, score = box
    return {"x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1), "score": float(score)}


def _stored_scores(digest: str, s: Mapping[str, Any]) -> dict[str, Any]:
    """A manifest's ``scores`` annotation in ``scores_to_json`` form."""
    style = s.get("style")
    return {
        "artifact": digest,
        "prompt": s["prompt"],
        "alignment": s["alignment"],
        "aesthetic": s["aesthetic"],
        "characters": [
            {
                "name": name,
                "similarity": c["similarity"],
                "ratio": c["ratio"],
                "reference_mean": c["references"]["mean_pairwise"],
                "detected": c["detected"],
                "query": c["query"],
                "box": _box_json(c["box"]),
            }
            for name, c in s["characters"].items()
        ],
        "style": None
        if not style
        else {
            "similarity": style["similarity"],
            "ratio": style["ratio"],
            "reference_mean": style["references"]["mean_pairwise"],
        },
    }


def _identity_model(models: Mapping[str, str]) -> str | None:
    return next((m for k, m in models.items() if k.startswith("consistency_ratio")), None)


def _era(s: Mapping[str, Any]) -> str:
    for key, model in s["models"].items():
        if key.startswith("consistency_ratio"):
            return "siglip2" if "siglip" in model else "dinov2"
    return "none"


def _look(request_prompt: str, name: str) -> str:
    m = re.search(re.escape(name) + r": (.*?)\.(?: [A-Z][\w ]*:| Style:|$)", request_prompt)
    return m.group(1) if m else ""


def _record(
    root: Path,
    manifests: Mapping[str, dict[str, Any]],
    m: Mapping[str, Any],
    *,
    store: str,
    source: dict[str, Any],
    framing: str | None,
    storyboard: str,
) -> dict[str, Any]:
    digest = m["digest"]
    s = m["annotations"]["scores"]
    prov = m["provenance"]
    request = prov["request"]
    era = _era(s)
    stored = _stored_scores(digest, s)
    cond = list(request.get("references") or [])
    chars = []
    for name, c in s["characters"].items():
        refs = list(c["references"]["references"])
        ref_prompts = {manifests[r]["provenance"]["prompt"] for r in refs if r in manifests}
        conditioning = next(
            (
                d
                for d in cond
                if d in manifests and manifests[d]["provenance"]["prompt"] in ref_prompts
            ),
            None,
        )
        chars.append(
            {
                "name": name,
                "kind": classify_kind(name, c["query"], _look(prov["prompt"], name)),
                "query": c["query"],
                "current_query": c["query"],
                "references": refs,
                "conditioning": conditioning,
            }
        )
    style_refs = list((s.get("style") or {}).get("references", {}).get("references", []))
    cfg = stored_gate(era)
    failures = _failures(stored, cfg)
    return {
        "digest": digest,
        "root": str(root),
        "width": int(request["width"]),
        "height": int(request["height"]),
        "prompt": s["prompt"],
        "request_prompt": prov["prompt"],
        "framing": framing,
        "scale": classify_scale(framing, s["prompt"]),
        "characters": chars,
        "style_references": style_refs,
        "source": {
            "store": store,
            "created_at": m["created_at"],
            "image_model": f"{prov['model']} {prov.get('model_version', '')}".strip(),
            **source,
        },
        "stored": {
            "era": era,
            "scores": stored,
            "identity_model": _identity_model(s["models"]),
            "gate": cfg.as_json(),
            "passed": not failures,
            "failures": failures,
        },
        "storyboard": storyboard,
    }


def _eval_pool(scratch: Path, storyboards: Path) -> tuple[list[dict[str, Any]], dict[str, list]]:
    data = json.loads(storyboards.read_text())
    boards = {c["id"]: c["storyboard"] for c in data["cases"] if c.get("storyboard")}
    by_prompt = {
        sh["image_prompt"]: (cid, sh) for cid, b in boards.items() for sh in b["shot_list"]["shots"]
    }
    root = scratch / EVAL_STORE
    manifests = _manifests(root)
    pool, prompts = [], {}
    for cid, b in boards.items():
        prompts[f"eval:{cid}"] = [(sh["id"], sh["image_prompt"]) for sh in b["shot_list"]["shots"]]
    for m in manifests.values():
        s = m["annotations"].get("scores")
        if not s:
            continue
        req, seed = m["provenance"]["prompt"], m["provenance"]["seed"]
        hit = None
        for cid, b in boards.items():
            if b["bible"]["style"].strip() not in req:
                continue
            for sh in b["shot_list"]["shots"]:
                for attempt in range(1, 4):
                    for i in range(8):
                        if seed_of("keyframe", sh["id"], req, attempt, i) == seed:
                            hit = (cid, sh, attempt, i)
        if hit is None and s["prompt"] in by_prompt:
            cid, sh = by_prompt[s["prompt"]]
            hit = (cid, sh, 1, None)
        if hit is None:
            continue
        cid, sh, attempt, i = hit
        pool.append(
            _record(
                root,
                manifests,
                m,
                store=EVAL_STORE,
                source={"kind": "eval", "case": cid, "group": cid, "shot": sh["id"],
                        "attempt": attempt, "candidate": i},
                framing=sh.get("framing"),
                storyboard=f"eval:{cid}",
            )
        )  # fmt: skip
    return pool, prompts


def _run_pool(folder: Path, store: str, group: str | None) -> tuple[list[dict[str, Any]], dict]:
    labels: dict[str, dict[str, str]] = {}
    for f in sorted(glob.glob(str(folder / "ledger" / "*.jsonl"))):
        for line in Path(f).read_text().splitlines():
            e = json.loads(line)
            lab = e.get("labels") or {}
            if (
                e.get("media")
                and lab.get("role") == "candidate"
                and lab.get("keyframes_pass") == "1"
            ):
                labels.setdefault(e["media"]["artifact"], lab)
    root = folder / "artifacts"
    manifests = _manifests(root)
    index: Counter[tuple[str, str]] = Counter()
    pool, prompts = [], defaultdict(dict)
    for digest, lab in labels.items():
        key = (lab["shot"], lab["attempt"])
        i = index[key]
        index[key] += 1
        m = manifests.get(digest)
        if not m or not m["annotations"].get("scores"):
            continue
        run_id = lab["run_id"]
        sb = f"run:{run_id}"
        if lab["attempt"] == "1":
            prompts[sb][lab["shot"]] = m["annotations"]["scores"]["prompt"]
        pool.append(
            _record(
                root,
                manifests,
                m,
                store=store,
                source={"kind": "run", "run_id": run_id, "group": group or run_id,
                        "shot": lab["shot"], "attempt": int(lab["attempt"]), "candidate": i},
                framing=None,
                storyboard=sb,
            )
        )  # fmt: skip
    return pool, {k: sorted(v.items()) for k, v in prompts.items()}


def _newest_queries(pool: Sequence[dict[str, Any]]) -> None:
    """Set each character's ``current_query`` to the newest query the pipeline gave the
    same character of the same storyboard."""
    newest: dict[tuple[str, str], tuple[str, str | None]] = {}
    for p in pool:
        for c in p["characters"]:
            key = (p["storyboard"], c["name"])
            at = p["source"]["created_at"]
            if key not in newest or at > newest[key][0]:
                newest[key] = (at, c["query"])
    for p in pool:
        for c in p["characters"]:
            c["current_query"] = newest[(p["storyboard"], c["name"])][1]


def build_pool(scratch: Path, storyboards: Path = STORYBOARDS) -> dict[str, Any]:
    pool, prompts = _eval_pool(scratch, storyboards)
    for folder, group in SOURCE_RUNS.items():
        path = Path(folder) if Path(folder).is_absolute() else scratch / folder
        if not (path / "artifacts").is_dir():
            print(f"skipped (absent): {path}", file=sys.stderr)
            continue
        store = folder if not Path(folder).is_absolute() else "runs (repository)"
        more, more_prompts = _run_pool(path, store, group)
        pool += more
        prompts.update(more_prompts)
    seen: dict[str, dict[str, Any]] = {}
    for p in pool:  # an image in two folders (a replayed run) counts once: the oldest
        if (
            p["digest"] not in seen
            or p["source"]["created_at"] < seen[p["digest"]]["source"]["created_at"]
        ):
            seen[p["digest"]] = p
    pool = list(seen.values())
    _newest_queries(pool)
    return {"pool": pool, "storyboards": prompts}


# =========================================================================== re-scoring


class _ReadOnly:
    """The two methods :class:`~studio.scoring.KeyframeScorer` uses, over the source
    stores, without writing annotations into them."""

    def __init__(self, paths: Mapping[str, Path]) -> None:
        self.paths = paths

    async def get(self, digest: str) -> bytes:
        return self.paths[digest].read_bytes()

    async def annotate(self, digest: str, namespace: str, data: Any) -> None:
        return None


def _logit(p: float) -> float:
    import math

    q = min(max(p, 1e-7), 1 - 1e-7)
    return math.log(q / (1 - q))


class _Phased:
    """One scoring model's calls, run in phases so only one model is on the GPU at a time:
    ``stub`` answers placeholders (its result is thrown away), ``live`` calls the model
    and records each answer, ``replay`` answers from the record. Every input of a model's
    call depends only on the detector's boxes (run first), so a pass per model with the
    others stubbed or replayed gives exactly the scores of one pass with all of them."""

    def __init__(self, model: Any) -> None:
        self.model, self.mode = model, "stub"
        self.memo: dict[Any, Any] = {}

    @property
    def name(self) -> str:
        return self.model.name

    def _call(self, key: Any, run: Any, stub: Any) -> Any:
        if self.mode == "stub":
            return stub
        if self.mode == "live" and key not in self.memo:
            self.memo[key] = run()
        return self.memo[key]

    def score(self, *args: Any) -> list[float]:  # alignment (prompt, images) / aesthetic (images)
        images = args[-1]
        key = (*args[:-1], *(hash(b) for b in images))
        return self._call(key, lambda: self.model.score(*args), [0.5] * len(images))

    def embed(self, images: Sequence[bytes], boxes: Any = None) -> list[list[float]]:
        key = (tuple(hash(b) for b in images), repr(boxes))
        if boxes is None:
            run = lambda: self.model.embed(images)  # noqa: E731
        else:
            run = lambda: self.model.embed(images, boxes)  # noqa: E731
        return self._call(key, run, [[1.0, 0.0] for _ in images])

    def detect(self, image: bytes, query: str) -> list[Any]:
        return self._call((hash(image), query), lambda: self.model.detect(image, query), [])

    def unload(self) -> None:
        self.model.unload()


async def rescore(data: dict[str, Any]) -> None:
    """Score every pool image with today's scorers (``media`` extra, GPU), one model at a
    time (:class:`_Phased`); sets ``current`` on each pool record."""
    from studio.scoring import KeyframeScorer
    from studio.scoring import local as models
    from studio.stages.keyframes import scores_to_json

    pool = data["pool"]
    paths: dict[str, Path] = {}
    for p in pool:
        root = Path(p["root"])
        for d in [p["digest"], *p["style_references"],
                  *(r for c in p["characters"] for r in c["references"])]:  # fmt: skip
            paths[d] = _blob(root, d)
    detector = _Phased(models.OwlDetector())
    siglip = _Phased(models.SiglipAlignment())
    style_model = _Phased(models.CsdStyleEmbedder())
    aesthetic = _Phased(models.LaionAesthetic())
    scorer = KeyframeScorer(
        cast(Any, _ReadOnly(paths)),
        alignment=cast(Any, siglip),
        identity=cast(Any, siglip),
        aesthetic=cast(Any, aesthetic),
        detector=cast(Any, detector),
        style=cast(Any, style_model),
    )

    async def one_pass() -> None:
        for p in pool:
            chars = [
                await scorer.character_refs(c["name"], c["references"], query=c["current_query"])
                for c in p["characters"]
            ]
            style = None
            if len(p["style_references"]) >= 2:
                style = await scorer.style_refs(p["style_references"])
            scores = await scorer.score(
                p["digest"], prompt=p["prompt"], characters=chars, style=style
            )
            p["current"] = {"scores": scores_to_json(scores), "models": scorer._models(scores)}

    phases = [detector, siglip, style_model, aesthetic]
    for live in phases:
        live.mode = "live"
        started = datetime.now(UTC)
        await one_pass()
        if live is siglip:
            _relative_alignment(data, paths, siglip.model)
        live.unload()
        live.mode = "replay"
        took = (datetime.now(UTC) - started).total_seconds()
        print(f"{live.name}: {len(live.memo)} calls, {took:.0f} s", file=sys.stderr, flush=True)
    await one_pass()  # every model replayed: the real scores
    extra = {p["digest"]: p.pop("_extra") for p in pool}
    for p in pool:
        p["current"]["extra_alignment"] = extra[p["digest"]]


def _relative_alignment(data: dict[str, Any], paths: Mapping[str, Path], siglip: Any) -> None:
    """Each image's alignment to its storyboard's other shot prompts (needs ``current``
    alignment from the SigLIP pass)."""
    pool = data["pool"]
    by_board: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pool:
        by_board[p["storyboard"]].append(p)
    for board, items in by_board.items():
        images = [paths[p["digest"]].read_bytes() for p in items]
        table = {}
        for shot, prompt in data["storyboards"].get(board, []):
            table[shot] = siglip.score(prompt, images)
        for j, p in enumerate(items):
            own = _logit(p["current"]["scores"]["alignment"])
            others = [_logit(v[j]) for shot, v in table.items() if shot != p["source"]["shot"]]
            below = sum(1.0 if o < own else 0.5 if o == own else 0.0 for o in others)
            p["_extra"] = {
                "alignment_rank": below / len(others) if others else None,
                "alignment_margin": own - max(others) if others else None,
                "storyboard_prompts": float(len(others) + 1),
            }


# =========================================================================== selection


def _min_box_fraction(p: Mapping[str, Any]) -> float | None:
    chars = p["current"]["scores"]["characters"]
    if not chars or not all(c["box"] for c in chars):
        return None
    area = p["width"] * p["height"]
    return min((c["box"]["x1"] - c["box"]["x0"]) * (c["box"]["y1"] - c["box"]["y0"]) / area
               for c in chars)  # fmt: skip


def _kind_of(p: Mapping[str, Any]) -> str:
    kinds = sorted({c["kind"] for c in p["characters"]})
    return "+".join(kinds) if kinds else "none"


def draw(
    pool: Sequence[dict[str, Any]],
    quotas: Mapping[str, Mapping[str, int]],
    *,
    seed: int = SEED,
    group_cap: int = GROUP_CAP,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The stratified draw (see the module docstring): the chosen records (each with its
    ``stratum``) and the per-stratum pool and chosen counts."""
    rng = random.Random(seed)
    strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in pool:
        strata[f"{p['stored']['era']}/{p['outcome']}"].append(p)
    per_group: Counter[str] = Counter()
    chosen: list[dict[str, Any]] = []
    counts: dict[str, Any] = {}
    plan: list[tuple[str, int]] = []
    for era, q in quotas.items():
        spare = 0
        for outcome, n in q.items():
            if outcome == "pass":
                continue
            have = len(strata.get(f"{era}/{outcome}", []))
            spare += max(0, n - have)
            plan.append((f"{era}/{outcome}", min(n, have)))
        plan.append((f"{era}/pass", q.get("pass", 0) + spare))
    for name, want in plan:
        cells: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        members = sorted(strata.get(name, []), key=lambda p: p["digest"])
        rng.shuffle(members)
        for p in members:
            cells[(p["source"]["group"], _kind_of(p), p["scale"])].append(p)
        # one candidate per shot attempt first: order each cell's members so repeats come last
        for key, ms in cells.items():
            seen: Counter[tuple[str, str, int]] = Counter()
            ranked = []
            for p in ms:
                k = (p["source"]["group"], p["source"]["shot"], p["source"]["attempt"])
                ranked.append((seen[k], len(ranked), p))
                seen[k] += 1
            cells[key] = [p for _, _, p in sorted(ranked, key=lambda t: (t[0], t[1]))]
        keys = sorted(cells)
        rng.shuffle(keys)
        got: list[dict[str, Any]] = []
        while len(got) < want and any(cells[k] for k in keys):
            for k in keys:
                if len(got) >= want:
                    break
                while cells[k]:
                    p = cells[k].pop(0)
                    if per_group[p["source"]["group"]] < group_cap:
                        per_group[p["source"]["group"]] += 1
                        got.append(dict(p, stratum=name))
                        break
        counts[name] = {"pool": len(strata.get(name, [])), "wanted": want, "chosen": len(got)}
        chosen += got
    return chosen, counts


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return value


_ROLE = {"consistency": "identity", "consistency_ratio": "identity", "style_ratio": "style"}


def _scorers(pool: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Role -> model of the re-scoring (one stack for every item; checked)."""
    roles: dict[str, set[str]] = defaultdict(set)
    for p in pool:
        for key, model in p["current"]["models"].items():
            prefix = key.split(":")[0]
            role: str = _ROLE.get(prefix) or prefix
            roles[role].add(model)
    if any(len(v) != 1 for v in roles.values()):
        raise ValueError(f"the re-scoring used more than one model per role: {dict(roles)}")
    return {k: next(iter(v)) for k, v in sorted(roles.items())}


def _stored_record(stored: Mapping[str, Any]) -> dict[str, Any]:
    """A pool's ``stored`` record (a pool file of the first build kept every model)."""
    out = dict(stored)
    if "models" in out:
        out["identity_model"] = _identity_model(out.pop("models"))
    return out


def _item(p: Mapping[str, Any]) -> LabelItem:
    extra = dict(p["current"].get("extra_alignment") or {})
    extra["min_box_fraction"] = _min_box_fraction(p)
    extra = _rounded(extra)
    return LabelItem(
        id=item_id(p["digest"]),
        digest=p["digest"],
        width=p["width"],
        height=p["height"],
        prompt=p["prompt"],
        request_prompt=p["request_prompt"],
        framing=p["framing"],
        scale=p["scale"],
        characters=[ItemCharacter(**c) for c in p["characters"]],
        style_references=p["style_references"],
        source=ItemSource(**p["source"]),
        stored=StoredScores(**_stored_record(p["stored"])),
        current=CurrentScores(scores=_rounded(p["current"]["scores"]), extra=extra),
        stratum=p["stratum"],
    )  # fmt: skip


def _manifest_text(labelset: LabelSet) -> str:
    """The manifest as JSON with one line per item (small, and diffs show items)."""
    data = labelset.model_dump(mode="json")
    items = data.pop("items")
    head = json.dumps(data, indent=1)
    lines = ",\n".join("  " + json.dumps(it, separators=(",", ":")) for it in items)
    return head[: head.rindex("}")].rstrip() + ',\n "items": [\n' + lines + "\n ]\n}\n"


def select(data: dict[str, Any], out: Path, images: Path) -> LabelSet:
    pool = [p for p in data["pool"] if p.get("current")]
    for p in pool:
        p["outcome"] = current_outcome(_failures(p["current"]["scores"], GateConfig()))
    chosen, counts = draw(pool, QUOTAS)
    items = sorted((_item(p) for p in chosen), key=lambda it: it.id)
    composition: dict[str, Counter[str]] = defaultdict(Counter)
    for p in chosen:
        composition["kind"][_kind_of(p)] += 1
        composition["scale"][p["scale"]] += 1
        composition["group"][p["source"]["group"]] += 1
        composition["stored_passed"][str(p["stored"]["passed"])] += 1
        composition["attempt"][str(p["source"]["attempt"])] += 1
    labelset = LabelSet(
        version=1,
        created=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        description=(
            "Keyframe candidates of the keyframes eval runs and pipeline runs of 2026-11-27 "
            "for hand labelling; see evals/labelset.py and "
            "evals/labelset_build.py."
        ),
        scorers=_scorers(chosen),
        sampling={
            "pool": len(pool),
            "pool_by_stratum": {k: v["pool"] for k, v in counts.items()},
            "strata": counts,
            "quotas": QUOTAS,
            "group_cap": GROUP_CAP,
            "seed": SEED,
            "composition": {k: dict(sorted(v.items())) for k, v in composition.items()},
            "rule": (
                "strata = stored identity era x current gate outcome; inside a stratum "
                "round-robin over (story group, subject kind, shot scale) cells, one "
                "candidate per shot attempt first, seeded order; at most group_cap per group"
            ),
        },
        items=items,
    )
    images.mkdir(parents=True, exist_ok=True)
    roots = {p["digest"]: Path(p["root"]) for p in chosen}
    for it in labelset.items:
        root = roots[it.digest]
        for d in it.image_digests():
            target = images / f"{d}.png"
            if not target.exists():
                shutil.copyfile(_blob(root, d), target)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_manifest_text(labelset), encoding="utf-8")
    return labelset


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m evals.labelset_build")
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("pool")
    a.add_argument("--scratch", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    b = sub.add_parser("rescore")
    b.add_argument("--pool", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("select")
    c.add_argument("--pool", type=Path, required=True)
    c.add_argument("--out", type=Path, default=MANIFEST_PATH)
    c.add_argument("--images", type=Path, default=None)
    args = p.parse_args(argv)
    if args.command == "pool":
        data = build_pool(args.scratch)
        args.out.write_text(json.dumps(data))
        n = Counter(
            (x["stored"]["era"], x["source"]["kind"], x["stored"]["passed"]) for x in data["pool"]
        )
        print(f"pool: {len(data['pool'])} candidates; (era, source, stored pass): {dict(n)}")
    elif args.command == "rescore":
        data = json.loads(args.pool.read_text())
        asyncio.run(rescore(data))
        args.out.write_text(json.dumps(data))
    else:
        data = json.loads(args.pool.read_text())
        labelset = select(data, args.out, args.images or images_dir())
        print(json.dumps(labelset.sampling, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
