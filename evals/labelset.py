"""The keyframe label set: ~180 keyframe candidates to label by hand.

The judge calibration (``docs/PLAN.md``, "Judge calibration" and "Learned
consistency judge") needs human labels on keyframe candidates. This module is the set
those labels refer to; :mod:`evals.labels` holds the labels, :mod:`serve.labelling` the
page that collects them, :mod:`evals.judges` the analysis.

Where things are
----------------
==========================================  ===========================================
``evals/datasets/keyframe-labels/           the set (committed): per item the image
manifest.json``                             digest, the shot's image prompt, the
                                            expected characters with their reference
                                            digests, the scores as stored when the gate
                                            ran and as re-scored with the current
                                            scorers, the gate's verdicts, provenance
``data/keyframe-labelset/<digest>.png``     the images (candidates and references; git-
                                            ignored, too big for git; override with
                                            ``SHOWRUNNER_LABELSET_IMAGES``)
``evals/datasets/keyframe-labels/           the hand labels (committed, append-only;
labels.jsonl``                              :mod:`evals.labels`)
==========================================  ===========================================

``python -m evals.labelset check`` lists images that are missing or whose bytes do not
match their digest (the images were copied out of scratch folders that do not survive
a reboot; the manifest's digests say exactly which bytes each label refers to).

How the set was built is :mod:`evals.labelset_build` (sources, strata, quotas); the
manifest's ``sampling`` field records it for this version.

Two score records per item
--------------------------
``stored``: the scores in the candidate's manifest when it was gated, with the gate
configuration of that time and its verdict. Before 2026-11-27 ~21:40 identity was DINOv2
on crops (threshold 0.6x); after, SigLIP 2 crop embeddings (0.8x): the ``era``.
``current``: the same image re-scored with today's scorers (SigLIP 2 alignment and
identity, OWLv2 crops, CSD style, LAION aesthetic) against the same references, plus
relative features the gate does not have (``extra``: the rank of the image's own prompt
among its storyboard's prompts, the detected box's share of the frame). The judges and
"the current gate" use ``current``, so every item's features come from one scorer stack.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from evals.report import ROOT

__all__ = [
    "IMAGES_DIR",
    "IMAGES_ENV",
    "LABELSET_DIR",
    "MANIFEST_PATH",
    "CurrentScores",
    "ItemCharacter",
    "ItemSource",
    "LabelItem",
    "LabelSet",
    "StoredScores",
    "check_images",
    "images_dir",
    "item_id",
    "load_labelset",
    "main",
]

LABELSET_DIR = ROOT / "evals" / "datasets" / "keyframe-labels"
MANIFEST_PATH = LABELSET_DIR / "manifest.json"
IMAGES_ENV = "SHOWRUNNER_LABELSET_IMAGES"
IMAGES_DIR = ROOT / "data" / "keyframe-labelset"

Scale = Literal["close", "medium", "wide"]
Kind = Literal["human", "animal", "other"]


def images_dir() -> Path:
    """Where the set's images are: ``$SHOWRUNNER_LABELSET_IMAGES`` or ``data/keyframe-labelset``."""
    env = os.environ.get(IMAGES_ENV)
    return Path(env) if env else IMAGES_DIR


def item_id(digest: str) -> str:
    """An item's id: opaque (it says nothing about scores or strata) and stable."""
    return "kf-" + hashlib.sha256(f"keyframe-label-item:{digest}".encode()).hexdigest()[:10]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ItemCharacter(_Model):
    """A character the shot expects on screen (a bible character; extras are not scored)."""

    name: str
    kind: Kind
    """human / animal / other (from the name, detector query and look; for strata)."""
    query: str | None
    """The detector query the stored scores used."""
    current_query: str | None
    """The query of the re-scoring: the newest query the pipeline gave this character of
    this storyboard (the subject LLM call, after the 2026-11-27 query fix), else ``query``."""
    references: list[str]
    """The scoring reference images (identity is measured against these)."""
    conditioning: str | None = None
    """The reference image the image model was conditioned on (shown to the labeller with
    the others; None when unknown)."""


class ItemSource(_Model):
    """Where the candidate came from."""

    store: str
    """The scratch folder it was copied from (gone after a reboot)."""
    kind: Literal["eval", "run"]
    """``eval``: the keyframes eval's image store; ``run``: a pipeline run's files."""
    case: str | None = None
    """The brief dataset case (eval)."""
    run_id: str | None = None
    group: str
    """The cross-validation group: the eval case, or the run (runs of one request share a
    group), so one story never sits on both sides of a split."""
    shot: str
    attempt: int
    candidate: int | None = None
    """The candidate's index in its attempt, when known."""
    created_at: str
    image_model: str


class StoredScores(_Model):
    era: Literal["dinov2", "siglip2", "none"]
    """The identity features of the time (none: no character on screen)."""
    scores: dict[str, Any]
    """:func:`studio.stages.keyframes.scores_to_json` form (rounded as stored)."""
    identity_model: str | None
    """The identity embedder of the time (id@revision; None: no character)."""
    gate: dict[str, Any]
    """The gate configuration of that time (``GateConfig.as_json()``)."""
    passed: bool
    failures: list[str]
    """Failed checks: alignment / character / detection / style."""


class CurrentScores(_Model):
    scores: dict[str, Any]
    """:func:`studio.stages.keyframes.scores_to_json` of the re-scoring (6 decimals; the
    scoring models are the set's ``scorers``)."""
    extra: dict[str, float | None]
    """Features the gate does not compute: ``alignment_rank`` (share of the storyboard's
    other shot prompts the image matches less well than its own, 1 = own prompt best),
    ``alignment_margin`` (own prompt's logit minus the best other prompt's; logits from
    the clipped sigmoid), ``storyboard_prompts`` (how many prompts were compared),
    ``min_box_fraction`` (the smallest character box's share of the frame; None: a
    character was not detected or none is expected)."""


class LabelItem(_Model):
    id: str
    digest: str
    width: int
    height: int
    prompt: str
    """The shot's image prompt for this attempt (what alignment is scored against)."""
    request_prompt: str
    """What the image model was asked (prompt + looks + style)."""
    framing: str | None = None
    scale: Scale
    characters: list[ItemCharacter]
    style_references: list[str]
    source: ItemSource
    stored: StoredScores
    current: CurrentScores | None = None
    stratum: str
    """The sampling stratum (:mod:`evals.labelset_build`)."""

    def image_digests(self) -> list[str]:
        """The candidate and every reference image it needs."""
        out = [self.digest]
        for ch in self.characters:
            out += ch.references + ([ch.conditioning] if ch.conditioning else [])
        out += self.style_references
        return list(dict.fromkeys(out))


class LabelSet(_Model):
    name: str = "keyframe-labels"
    version: int
    created: str
    description: str
    sampling: dict[str, Any]
    """Pool sizes, strata, quotas and the random seed (:mod:`evals.labelset_build`)."""
    scorers: dict[str, str] = {}
    """The re-scoring's models: role (alignment, identity, detector, style, aesthetic) ->
    id@revision."""
    items: list[LabelItem] = Field(min_length=1)

    @cached_property
    def by_id(self) -> dict[str, LabelItem]:
        return {it.id: it for it in self.items}

    def order(self) -> list[str]:
        """The labelling order: fixed and random (a hash of the version and the id), so it
        reveals neither scores, verdicts nor strata."""
        return sorted(
            (it.id for it in self.items),
            key=lambda i: hashlib.sha256(f"{self.name}:{self.version}:{i}".encode()).hexdigest(),
        )

    def all_digests(self) -> list[str]:
        return list(dict.fromkeys(d for it in self.items for d in it.image_digests()))

    def fingerprint(self) -> str:
        """sha256 (12 hex) over the items' ids and digests: what a label refers to."""
        h = hashlib.sha256()
        for it in self.items:
            h.update(f"{it.id}:{it.digest}\n".encode())
        return h.hexdigest()[:12]


def load_labelset(path: Path = MANIFEST_PATH) -> LabelSet:
    data = json.loads(path.read_text(encoding="utf-8"))
    labelset = LabelSet.model_validate(data)
    ids = [it.id for it in labelset.items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate item ids")
    for it in labelset.items:
        if it.id != item_id(it.digest):
            raise ValueError(f"{path}: item {it.id} does not match its digest")
    return labelset


def check_images(labelset: LabelSet, directory: Path | None = None) -> dict[str, list[str]]:
    """``{"missing": [...], "corrupt": [...]}``: images not in ``directory`` or whose
    sha256 is not their digest (empty lists: all present)."""
    root = directory or images_dir()
    missing, corrupt = [], []
    for digest in labelset.all_digests():
        path = root / f"{digest}.png"
        if not path.is_file():
            missing.append(digest)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            corrupt.append(digest)
    return {"missing": missing, "corrupt": corrupt}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m evals.labelset", description="Check the keyframe label set's images."
    )
    sub = p.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="report missing or corrupt images of the label set")
    check.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    check.add_argument("--images", type=Path, default=None)
    args = p.parse_args(argv)
    labelset = load_labelset(args.manifest)
    root = args.images or images_dir()
    result = check_images(labelset, root)
    n = len(labelset.all_digests())
    print(
        f"label set v{labelset.version}: {len(labelset.items)} items, {n} images "
        f"(candidates and references) in {root}"
    )
    for kind in ("missing", "corrupt"):
        print(f"{kind}: {len(result[kind])}/{n}")
        for digest in result[kind][:20]:
            print(f"  {digest}")
        if len(result[kind]) > 20:
            print(f"  ... and {len(result[kind]) - 20} more")
    return 1 if result["missing"] or result["corrupt"] else 0


if __name__ == "__main__":
    sys.exit(main())
