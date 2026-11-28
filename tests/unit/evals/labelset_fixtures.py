"""A synthetic label set and SYNTHETIC labels with a known answer, for the tests only.

Nothing here is a human judgement: the labels are drawn from a planted rule
(:func:`planted_labels`) or shuffled, and are written only to temporary files.
"""

from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path

from evals.labels import Label, append_label
from evals.labelset import (
    CurrentScores,
    ItemCharacter,
    ItemSource,
    LabelItem,
    LabelSet,
    StoredScores,
    item_id,
)
from studio.scoring import GateConfig

PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00"
    b"\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\xc9\xfe"
    b"\x92\xef\x00\x00\x00\x00IEND\xaeB`\x82"
)
"""A 1x1 PNG (its digest is not what the items claim: the API tests write their own)."""


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def synthetic_labelset(n: int = 180, groups: int = 15, seed: int = 0) -> LabelSet:
    """``n`` items in ``groups`` story groups; one character each except every 9th item
    (none); scores drawn at random (alignment from a logit-normal, identity ratio around
    0.85, style around 0.8)."""
    rng = random.Random(seed)
    items = []
    for i in range(n):
        digest = _digest(f"synthetic-candidate-{seed}-{i}")
        refs = [_digest(f"synthetic-ref-{seed}-{i % groups}-{k}") for k in range(2)]
        with_char = i % 9 != 0
        z = rng.gauss(2.0, 3.0)
        alignment = 1 / (1 + math.exp(-z))
        ratio = rng.gauss(0.85, 0.08)
        detected = rng.random() > 0.1
        box = {"x0": 10, "y0": 10, "x1": 10 + rng.randint(5, 60), "y1": 70, "score": 0.5}
        chars = (
            [
                {
                    "name": "Pip",
                    "similarity": ratio * 0.9,
                    "ratio": ratio,
                    "reference_mean": 0.9,
                    "detected": detected,
                    "query": "red fox",
                    "box": box if detected else None,
                }
            ]
            if with_char
            else []
        )
        scores = {
            "artifact": digest,
            "prompt": f"shot {i}",
            "alignment": alignment,
            "aesthetic": rng.gauss(5.8, 0.4),
            "characters": chars,
            "style": {"similarity": 0.6, "ratio": rng.gauss(0.8, 0.1), "reference_mean": 0.7},
        }
        items.append(
            LabelItem(
                id=item_id(digest),
                digest=digest,
                width=100,
                height=100,
                prompt=f"A small red fox, shot {i}.",
                request_prompt=f"A small red fox, shot {i}. Pip: a red fox. Style: soft.",
                scale=("close", "medium", "wide")[i % 3],
                characters=(
                    [
                        ItemCharacter(
                            name="Pip",
                            kind="animal",
                            query="red fox",
                            current_query="red fox",
                            references=refs,
                        )
                    ]
                    if with_char
                    else []
                ),
                style_references=refs,
                source=ItemSource(
                    store="synthetic",
                    kind="eval",
                    case=f"case-{i % groups}",
                    group=f"case-{i % groups}",
                    shot=f"sc01-sh{i % 10:02d}",
                    attempt=1,
                    created_at="2026-11-27T00:00:00Z",
                    image_model="synthetic",
                ),
                stored=StoredScores(
                    era="siglip2" if with_char else "none",
                    scores=scores,
                    identity_model="synthetic" if with_char else None,
                    gate=GateConfig().as_json(),
                    passed=True,
                    failures=[],
                ),
                current=CurrentScores(
                    scores=scores,
                    extra={
                        "alignment_rank": rng.random(),
                        "alignment_margin": rng.gauss(0, 2),
                        "storyboard_prompts": 6.0,
                        "min_box_fraction": (box["x1"] - 10) * 60 / 10000 if detected else None,
                    },
                ),
                stratum="synthetic",
            )
        )
    return LabelSet(
        version=1, created="2026-11-27", description="synthetic", sampling={}, items=items
    )


def planted_score(item: LabelItem) -> float:
    """The planted rule's latent score: alignment logit and identity ratio, standardised."""
    assert item.current is not None
    s = item.current.scores
    a = math.log(
        min(max(s["alignment"], 1e-6), 1 - 1e-6) / (1 - min(max(s["alignment"], 1e-6), 1 - 1e-6))
    )
    r = s["characters"][0]["ratio"] if s["characters"] else 0.85
    return 2.0 * (a - 2.0) / 3.0 + 2.0 * (r - 0.85) / 0.08


def planted_labels(
    labelset: LabelSet, *, seed: int = 1, shuffle: bool = False, labeller: str = "synthetic"
) -> list[Label]:
    """SYNTHETIC "acceptable" labels: Bernoulli(sigmoid(planted score)); ``shuffle``:
    the same labels permuted across items (no signal left)."""
    rng = random.Random(seed)
    stamp = f"v{labelset.version}:{labelset.fingerprint()}"
    accept = [rng.random() < 1 / (1 + math.exp(-planted_score(it))) for it in labelset.items]
    if shuffle:
        rng.shuffle(accept)
    out = []
    for it, ok in zip(labelset.items, accept, strict=True):
        s = it.current.scores if it.current else {}
        out.append(
            Label(
                item=it.id,
                labeller=labeller,
                at="2026-11-27T00:00:00Z",
                alignment="yes" if s["alignment"] > 0.5 else "no",
                identity={c.name: "yes" if ok else "no" for c in it.characters},
                acceptable="yes" if ok else "no",
                labelset=stamp,
            )
        )
    return out


def write(labelset: LabelSet, labels: list[Label], tmp: Path) -> tuple[Path, Path]:
    manifest = tmp / "manifest.json"
    manifest.write_text(labelset.model_dump_json(indent=1))
    path = tmp / "labels.jsonl"
    for lab in labels:
        append_label(path, lab)
    return manifest, path
