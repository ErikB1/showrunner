"""Keyframe scoring: prompt alignment, character and style consistency, aesthetics, gate.

* :mod:`studio.scoring.models`: the four model protocols (:class:`AlignmentModel`,
  :class:`ImageEmbedder`, :class:`AestheticModel`, :class:`SubjectDetector`) and their
  deterministic fakes.
* :mod:`studio.scoring.local`: the local models (SigLIP 2, DINOv2, OWLv2, CSD, LAION
  aesthetic head); ``media`` extra, imported only on use.
* :mod:`studio.scoring.scorer`: :class:`KeyframeScorer` (scores a stored candidate,
  writes the scores to its manifest, emits ``ScoreRecorded``) and :class:`ReferenceSet`
  (consistency relative to how alike the references are).
* :mod:`studio.scoring.gate`: :func:`gate`, pure code: pass / fail with reasons, best
  candidate.
* :mod:`studio.scoring.judge`: the learned judge (:class:`JudgeModel`, JSON, pure-Python
  inference), an option of the gate that is off by default.
"""

from studio.scoring.gate import Failure, GateConfig, GateDecision, Verdict, gate
from studio.scoring.judge import FEATURES as JUDGE_FEATURES
from studio.scoring.judge import JudgeModel, features_of, load_judge
from studio.scoring.models import (
    AestheticModel,
    AlignmentModel,
    Box,
    FakeAesthetic,
    FakeAlignment,
    FakeDetector,
    FakeEmbedder,
    ImageEmbedder,
    SubjectDetector,
    cosine,
    short_query,
)
from studio.scoring.scorer import (
    SCORES_NAMESPACE,
    CandidateScores,
    CharacterRefs,
    CharacterScore,
    KeyframeScorer,
    ReferenceSet,
    StyleScore,
)

__all__ = [
    "JUDGE_FEATURES",
    "SCORES_NAMESPACE",
    "AestheticModel",
    "AlignmentModel",
    "Box",
    "CandidateScores",
    "CharacterRefs",
    "CharacterScore",
    "Failure",
    "FakeAesthetic",
    "FakeAlignment",
    "FakeDetector",
    "FakeEmbedder",
    "GateConfig",
    "GateDecision",
    "ImageEmbedder",
    "JudgeModel",
    "KeyframeScorer",
    "ReferenceSet",
    "StyleScore",
    "SubjectDetector",
    "Verdict",
    "cosine",
    "features_of",
    "gate",
    "load_judge",
    "short_query",
]
