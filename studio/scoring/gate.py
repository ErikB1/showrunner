"""The keyframe gate: which of a shot's candidates pass, which is best, and why others fail.

Pure code over :class:`~studio.scoring.scorer.CandidateScores` (no models, no I/O)::

    decision = gate(scores, GateConfig())
    if decision.best is not None:
        accept(decision.best)
    else:
        revise_prompt(decision.reasons())      # text for the prompt-revision step

Checks (each failure is a :class:`Failure` with the value, threshold and a sentence):

==================  =========================================================  ==========
check               passes when                                                 threshold
==================  =========================================================  ==========
alignment           SigLIP 2 match probability >= ``min_alignment``             absolute,
                                                                                UNCALIBRATED
character identity  similarity to the character's references >=                 relative
                    ``min_character_ratio`` x the references' own mutual        (ratio);
                    similarity (:class:`~studio.scoring.scorer.ReferenceSet`)   UNCALIBRATED
character detected  a crop was found (only if ``require_detection``)            --
style               the same ratio against the style references                 relative;
                    (``min_style_ratio``), when style was scored                UNCALIBRATED
==================  =========================================================  ==========

**Learned judge (off by default).** ``GateConfig(judge=...)`` (a
:class:`~studio.scoring.judge.JudgeModel` fitted on the hand labels, ``evals/judges.py``)
replaces the pass / fail of the checks above: a candidate passes when the judge's
probability that it is acceptable is at least the judge's threshold. A candidate the
judge fails gets a ``judge`` failure plus the threshold checks it also fails (their
sentences tell the prompt revision what to fix). Without a judge nothing changes.

The aesthetic score only ranks (no threshold). The **best** candidate is the passing one
with the highest rank score: per metric, candidates are ranked within the shot (0 =
worst, 1 = best; ties share a rank), and the rank score is the weighted mean over the
metrics present (``weights``). Ranks make metrics of different scales comparable without
calibration; ties go to the earlier candidate.

A value that is not a number (NaN) fails its check: every check passes only when
``value >= threshold``.

All default thresholds are uncalibrated (``GateConfig.calibrated`` is False), not fitted
to human labels; calibration against human labels is ``evals/judges.py``'s job. Alignment and style
were read off the small synthetic validation of ``evals/scoring.py`` (report:
``evals/reports/scoring-local-scorers-<date>.md``), between the matching and the
non-matching scores of that one set of 52 generated images. The character ratio (0.8,
on SigLIP 2 crop embeddings; it was 0.6 on DINOv2 until 2026-11-27) was read off the
keyframe images of 10 human characters, where it passed 306 of 392 own-character crops
and 15 of 3424 crops of another character (DINOv2 at 0.6: 178 and 51); on the synthetic
set it passes 15 of 16 own and 0 of 48 other images (the miss: a character OWLv2 does
not detect).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from pydantic import JsonValue

from studio.scoring.judge import JudgeModel
from studio.scoring.scorer import CandidateScores

__all__ = ["Failure", "GateConfig", "GateDecision", "Verdict", "gate"]


@dataclass(frozen=True)
class GateConfig:
    """Gate thresholds and ranking weights (all uncalibrated defaults)."""

    min_alignment: float = 0.1
    """UNCALIBRATED absolute floor on the SigLIP 2 match probability."""
    min_character_ratio: float = 0.8
    """Relative: candidate-to-references similarity over the references' mutual one (on
    the SigLIP 2 crop embeddings; see the module docstring)."""
    min_style_ratio: float = 0.55
    """Relative, as ``min_character_ratio``, against the style references."""
    require_detection: bool = False
    """Fail a candidate in which an expected character was not detected (off by default:
    the detector's recall on stylised characters is not measured yet)."""
    weights: Mapping[str, float] = field(
        default_factory=lambda: MappingProxyType(
            {"alignment": 1.0, "consistency": 1.0, "style": 0.5, "aesthetic": 0.5}
        )
    )
    calibrated: bool = False
    """False: the thresholds are defaults, not fitted to human labels."""
    judge: JudgeModel | None = None
    """A learned judge that decides pass / fail instead of the thresholds (see the module
    docstring). None (the default): the threshold checks decide."""

    def as_json(self) -> dict[str, JsonValue]:
        out: dict[str, JsonValue] = {
            "min_alignment": self.min_alignment,
            "min_character_ratio": self.min_character_ratio,
            "min_style_ratio": self.min_style_ratio,
            "require_detection": self.require_detection,
            "weights": dict(self.weights),
            "calibrated": self.calibrated,
        }
        if self.judge is not None:  # only then: earlier gate JSON stays as it was
            out["judge"] = self.judge.as_json()
        return out


@dataclass(frozen=True)
class Failure:
    """One failed check of one candidate."""

    check: str
    """``alignment``, ``character``, ``detection``, ``style`` or ``judge``."""
    subject: str | None
    """The character's name for ``character`` / ``detection``."""
    value: float
    threshold: float
    reason: str
    """A sentence for the prompt-revision step."""


@dataclass(frozen=True)
class Verdict:
    artifact: str
    passed: bool
    failures: tuple[Failure, ...]
    rank_score: float
    """Weighted mean of the within-shot ranks, in [0, 1]."""


@dataclass(frozen=True)
class GateDecision:
    verdicts: tuple[Verdict, ...]
    """One per candidate, in the order given (an artifact given twice, e.g. when a prompt
    revision repeats a prompt, is judged twice; :meth:`verdict` returns the first)."""
    best: str | None
    """The best passing candidate's artifact digest; None if none passed."""
    config: GateConfig

    def verdict(self, artifact: str) -> Verdict:
        return next(v for v in self.verdicts if v.artifact == artifact)

    def reasons(self) -> list[str]:
        """Every distinct failure sentence, most frequent first (for prompt revision)."""
        counts: dict[str, int] = {}
        for v in self.verdicts:
            for f in v.failures:
                counts[f.reason] = counts.get(f.reason, 0) + 1
        return sorted(counts, key=lambda r: -counts[r])

    def as_json(self) -> dict[str, JsonValue]:
        return {
            "best": self.best,
            "config": self.config.as_json(),
            "verdicts": [
                {
                    "artifact": v.artifact,
                    "passed": v.passed,
                    "rank_score": round(v.rank_score, 6),
                    "failures": [
                        {
                            "check": f.check,
                            "subject": f.subject,
                            "value": round(f.value, 6),
                            "threshold": f.threshold,
                            "reason": f.reason,
                        }
                        for f in v.failures
                    ],
                }
                for v in self.verdicts
            ],
        }


def _failures(c: CandidateScores, cfg: GateConfig) -> list[Failure]:
    checks = _check_failures(c, cfg)
    if cfg.judge is None:
        return checks
    p, threshold = cfg.judge.probability(c), cfg.judge.threshold
    if p >= threshold:
        return []
    judged = Failure(
        "judge",
        None,
        p,
        threshold,
        f"the learned judge rates the candidate unlikely to be acceptable (probability "
        f"{p:.2f}, needs {threshold:.2f})",
    )
    return [judged, *checks]


def _check_failures(c: CandidateScores, cfg: GateConfig) -> list[Failure]:
    out = []
    if not c.alignment >= cfg.min_alignment:
        out.append(
            Failure(
                "alignment",
                None,
                c.alignment,
                cfg.min_alignment,
                f"the image does not match the prompt well (SigLIP 2 match "
                f"{c.alignment:.3f}, below the uncalibrated floor {cfg.min_alignment:.3f})",
            )
        )
    for ch in c.characters:
        if cfg.require_detection and not ch.detected:
            out.append(
                Failure(
                    "detection",
                    ch.name,
                    0.0,
                    1.0,
                    f"{ch.name} was not found in the image (detector query {ch.query!r})",
                )
            )
        if not ch.ratio >= cfg.min_character_ratio:
            out.append(
                Failure(
                    "character",
                    ch.name,
                    ch.ratio,
                    cfg.min_character_ratio,
                    f"{ch.name} does not look like the character references (similarity "
                    f"{ch.similarity:.2f} is {ch.ratio:.2f}x the references' mutual "
                    f"similarity {ch.reference_mean:.2f}; needs {cfg.min_character_ratio:.2f}x)",
                )
            )
    if c.style is not None and not c.style.ratio >= cfg.min_style_ratio:
        out.append(
            Failure(
                "style",
                None,
                c.style.ratio,
                cfg.min_style_ratio,
                f"the visual style drifts from the style references (similarity "
                f"{c.style.similarity:.2f} is {c.style.ratio:.2f}x the references' mutual "
                f"similarity {c.style.reference_mean:.2f}; needs {cfg.min_style_ratio:.2f}x)",
            )
        )
    return out


def _ranks(values: Sequence[float]) -> list[float]:
    """Each value's rank in [0, 1] (1 = highest); ties share their mean rank."""
    n = len(values)
    if n == 1:
        return [1.0]
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean_rank = (i + j) / 2 / (n - 1)
        for k in range(i, j + 1):
            ranks[order[k]] = mean_rank
        i = j + 1
    return ranks


def _metric_values(c: CandidateScores) -> dict[str, float]:
    out = {"alignment": c.alignment, "aesthetic": c.aesthetic}
    if c.characters:
        out["consistency"] = sum(ch.ratio for ch in c.characters) / len(c.characters)
    if c.style is not None:
        out["style"] = c.style.ratio
    return out


def gate(candidates: Sequence[CandidateScores], config: GateConfig | None = None) -> GateDecision:
    """Judge a shot's candidates (see the module docstring)."""
    cfg = config or GateConfig()
    if not candidates:
        raise ValueError("no candidates to gate")
    names = [tuple(sorted(ch.name for ch in c.characters)) for c in candidates]
    if len(set(names)) != 1 or len({c.style is None for c in candidates}) != 1:
        raise ValueError("candidates of one shot must be scored on the same characters / style")
    metrics = [_metric_values(c) for c in candidates]
    ranked = {m: _ranks([v[m] for v in metrics]) for m in metrics[0]}
    used = {m: w for m, w in cfg.weights.items() if m in ranked and w > 0}
    total = sum(used.values())
    verdicts = []
    for i, c in enumerate(candidates):
        rank = sum(w * ranked[m][i] for m, w in used.items()) / total if total else 0.0
        failures = tuple(_failures(c, cfg))
        verdicts.append(Verdict(c.artifact, not failures, failures, rank))
    passing = [v for v in verdicts if v.passed]
    best = max(passing, key=lambda v: v.rank_score).artifact if passing else None
    return GateDecision(verdicts=tuple(verdicts), best=best, config=cfg)
