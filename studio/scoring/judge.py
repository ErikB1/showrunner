"""The learned keyframe judge: a small model over the stacked scores, usable in the gate.

The model is fitted by ``evals/judges.py`` (scikit-learn, ``judge`` extra) on the
hand labels of the keyframe label set ("is this acceptable as the shot's keyframe") and
saved as **JSON** (no pickle: a model file is data, never code). This module reads it and
scores a candidate in pure Python, so the gate needs neither scikit-learn nor numpy::

    judge = load_judge(Path("evals/reports/judge-logistic.json"))
    decision = gate(scores, GateConfig(judge=judge))       # off unless given

Features (:func:`features_of`; what :class:`~studio.scoring.scorer.CandidateScores`
holds, so the gate can compute them):

=====================  ===================================================================
``alignment_logit``    log-odds of the SigLIP 2 match probability (clipped to 1e-6)
``aesthetic``          LAION aesthetic score
``identity_min``       the lowest identity ratio among the characters on screen (1.0: none)
``identity_mean``      their mean ratio (1.0: none)
``detected_share``     the share of them the detector found (1.0: none)
``has_characters``     1.0 if the shot expects a character
``style_ratio``        style ratio (1.0: style not scored)
=====================  ===================================================================

Two model kinds: ``logistic`` (standardised features, coefficients, intercept) and
``gbm`` (scikit-learn ``GradientBoostingClassifier`` trees: initial log-odds plus the
learning rate times each regression tree's leaf value; features compared as float32,
as scikit-learn's trees do). Both give a probability; the candidate passes when it is at
least the model's ``threshold`` (the operating point chosen when it was fitted).
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from studio.scoring.scorer import CandidateScores

__all__ = [
    "FEATURES",
    "JUDGE_FORMAT",
    "JudgeModel",
    "Tree",
    "features_of",
    "load_judge",
]

JUDGE_FORMAT = "showrunner-keyframe-judge/1"
FEATURES: tuple[str, ...] = (
    "alignment_logit",
    "aesthetic",
    "identity_min",
    "identity_mean",
    "detected_share",
    "has_characters",
    "style_ratio",
)
_EPS = 1e-6


def _logit(p: float) -> float:
    q = min(max(p, _EPS), 1.0 - _EPS)
    return math.log(q / (1.0 - q))


def features_of(scores: CandidateScores) -> dict[str, float]:
    """The gate-usable features of one candidate (see the module docstring)."""
    ratios = [c.ratio for c in scores.characters]
    return {
        "alignment_logit": _logit(scores.alignment),
        "aesthetic": scores.aesthetic,
        "identity_min": min(ratios) if ratios else 1.0,
        "identity_mean": sum(ratios) / len(ratios) if ratios else 1.0,
        "detected_share": (
            sum(c.detected for c in scores.characters) / len(ratios) if ratios else 1.0
        ),
        "has_characters": 1.0 if ratios else 0.0,
        "style_ratio": scores.style.ratio if scores.style is not None else 1.0,
    }


def _f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


@dataclass(frozen=True)
class Tree:
    """One regression tree (scikit-learn's arrays; ``left[i] == -1``: a leaf)."""

    feature: tuple[int, ...]
    threshold: tuple[float, ...]
    left: tuple[int, ...]
    right: tuple[int, ...]
    value: tuple[float, ...]

    def predict(self, x: Sequence[float]) -> float:
        node = 0
        while self.left[node] != -1:
            go_left = _f32(x[self.feature[node]]) <= self.threshold[node]
            node = self.left[node] if go_left else self.right[node]
        return self.value[node]

    def as_json(self) -> dict[str, list[Any]]:
        return {
            "feature": list(self.feature),
            "threshold": list(self.threshold),
            "left": list(self.left),
            "right": list(self.right),
            "value": list(self.value),
        }


@dataclass(frozen=True)
class JudgeModel:
    """A fitted judge (see the module docstring). Build it with :func:`load_judge` or
    :meth:`from_json`; ``evals/judges.py`` exports one from scikit-learn."""

    kind: Literal["logistic", "gbm"]
    features: tuple[str, ...]
    threshold: float
    intercept: float = 0.0
    """logistic: the intercept; gbm: the initial log-odds."""
    coef: tuple[float, ...] = ()
    mean: tuple[float, ...] = ()
    scale: tuple[float, ...] = ()
    learning_rate: float = 0.0
    trees: tuple[Tree, ...] = ()
    trained: Mapping[str, Any] = field(default_factory=dict)
    """What it was fitted on (label set, labeller, n, date, cross-validated AUC)."""

    def __post_init__(self) -> None:
        unknown = set(self.features) - set(FEATURES)
        if unknown:
            raise ValueError(f"unknown judge features {sorted(unknown)}")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("a judge threshold is a probability")
        n = len(self.features)
        if self.kind == "logistic" and not len(self.coef) == len(self.mean) == len(self.scale) == n:
            raise ValueError("a logistic judge needs one coefficient, mean and scale per feature")
        if self.kind == "gbm" and not self.trees:
            raise ValueError("a gbm judge needs trees")
        for tree in self.trees:
            if any(f >= n for f in tree.feature):
                raise ValueError("a tree splits on a feature the judge does not have")

    def vector(self, scores: CandidateScores) -> list[float]:
        values = features_of(scores)
        return [values[f] for f in self.features]

    def raw(self, x: Sequence[float]) -> float:
        """The log-odds for a feature vector (in :attr:`features` order)."""
        if self.kind == "logistic":
            return self.intercept + sum(
                c * (v - m) / s
                for c, v, m, s in zip(self.coef, x, self.mean, self.scale, strict=True)
            )
        return self.intercept + self.learning_rate * sum(t.predict(x) for t in self.trees)

    def probability_of(self, x: Sequence[float]) -> float:
        z = self.raw(x)
        if math.isnan(z):
            return math.nan
        return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))

    def probability(self, scores: CandidateScores) -> float:
        """P(acceptable) for one candidate's scores."""
        return self.probability_of(self.vector(scores))

    def as_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "format": JUDGE_FORMAT,
            "kind": self.kind,
            "features": list(self.features),
            "threshold": self.threshold,
            "intercept": self.intercept,
            "trained": dict(self.trained),
        }
        if self.kind == "logistic":
            out.update(coef=list(self.coef), mean=list(self.mean), scale=list(self.scale))
        else:
            out.update(learning_rate=self.learning_rate, trees=[t.as_json() for t in self.trees])
        return out

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> JudgeModel:
        if data.get("format") != JUDGE_FORMAT:
            raise ValueError(f"not a keyframe judge file (format {data.get('format')!r})")
        trees = tuple(
            Tree(
                feature=tuple(int(v) for v in t["feature"]),
                threshold=tuple(float(v) for v in t["threshold"]),
                left=tuple(int(v) for v in t["left"]),
                right=tuple(int(v) for v in t["right"]),
                value=tuple(float(v) for v in t["value"]),
            )
            for t in data.get("trees") or []
        )
        return cls(
            kind=data["kind"],
            features=tuple(data["features"]),
            threshold=float(data["threshold"]),
            intercept=float(data["intercept"]),
            coef=tuple(float(v) for v in data.get("coef") or []),
            mean=tuple(float(v) for v in data.get("mean") or []),
            scale=tuple(float(v) for v in data.get("scale") or []),
            learning_rate=float(data.get("learning_rate") or 0.0),
            trees=trees,
            trained=dict(data.get("trained") or {}),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_json(), indent=1) + "\n", encoding="utf-8")


def load_judge(path: Path) -> JudgeModel:
    """A judge saved by ``python -m evals.run judges --save-judge PATH``."""
    return JudgeModel.from_json(json.loads(path.read_text(encoding="utf-8")))
