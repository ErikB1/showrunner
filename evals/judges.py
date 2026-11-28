"""Judge calibration and the learned consistency judge, on the hand labels.

``python -m evals.run judges`` (after the labelling session, docs/labelling-and-judges.md)
reads the label set (:mod:`evals.labelset`) and the hand labels (:mod:`evals.labels`)
and writes ``evals/reports/judges-<labeller>-labels-v<N>-<date>.md`` / ``.json``. Before
any hand label exists it says so and writes nothing (:class:`NotEnoughLabels`).

What it measures
----------------
* **Learned judge.** Target: the human's "acceptable as the shot's keyframe". Features:
  the scores the gate already has (:data:`studio.scoring.judge.FEATURES`), and a second
  set with relative features the gate does not compute (:data:`EXTRA_FEATURES`: the rank
  of the image's own prompt among its storyboard's prompts, the logit margin over the
  best other prompt, the smallest character box's share of the frame). Models: logistic
  regression (standardised) and a small gradient-boosted model (scikit-learn, ``judge``
  extra). **Grouped cross-validation** (:func:`grouped_folds`): every item of one story
  group (an eval case, or a run; runs of one request share a group) is in the same fold,
  so no story is on both sides. Out-of-fold probabilities give the AUC; its 95% interval
  is a **cluster bootstrap over groups** (items of a story are not independent). The
  operating point of each fold is chosen on that fold's training items only (the
  threshold maximising balanced accuracy on their in-sample probabilities) and applied
  to its held-out items, so the confusion matrix is out of sample too.
* **Single metrics** next to it: each metric's AUC as is (no fitting; the direction,
  higher is better, is fixed beforehand), at the gate's current threshold, and at its
  **best threshold, which is read off the same labels (in-sample, optimistic) and
  labelled so**.
* **Calibration** (:class:`Calibration`): Cohen's kappa, with its cluster-bootstrap
  interval, between the human "acceptable" and each rater: the current gate (default
  thresholds on the current scores), the gate as it was (stored scores and thresholds of
  the time), and the learned judges out of fold. Another judge is one more call:
  ``calibration.add_rater("vlm:<model>", {item_id: passed, ...})``.
* **Per question**: the alignment answer against the alignment score and the gate's
  alignment check; each character's identity answer against its identity ratio and
  check, split into close-ups and other shots; "not in the frame" against the detector.

Synthetic labels exist only in the tests (planted signal recovered, shuffled labels at
chance). Nothing here invents a human label.
"""

from __future__ import annotations

import itertools
import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.labels import LABELS_PATH, Label, check_against, latest, load_hand_labels
from evals.labelset import MANIFEST_PATH, LabelItem, LabelSet, load_labelset
from evals.report import EvalReport, Table, source_hash
from studio.scoring import GateConfig, gate
from studio.scoring.judge import FEATURES, JudgeModel, Tree, features_of
from studio.stages.keyframes import scores_from_json

__all__ = [
    "EXTRA_FEATURES",
    "MIN_LABELS",
    "MIN_PER_CLASS",
    "Calibration",
    "CrossValidated",
    "LabelsUnusable",
    "NotEnoughLabels",
    "auc",
    "balanced_accuracy",
    "best_threshold",
    "cluster_bootstrap",
    "cohen_kappa",
    "confusion",
    "cross_validate",
    "export_judge",
    "fit_model",
    "grouped_folds",
    "item_features",
    "judges_report",
    "make_model",
    "permutation_null",
    "run_judges",
]

EXTRA_FEATURES: tuple[str, ...] = ("alignment_rank", "alignment_margin", "min_box_fraction")
MIN_LABELS = 40
"""Fewer counting hand labels than this: no report (the numbers would mean nothing)."""
MIN_PER_CLASS = 8
"""Fewer acceptable or fewer unacceptable items than this: no report."""
FOLDS = 5
BOOTSTRAP_REPS = 2000
NULL_REPS = 200
"""Label permutations for the learned judge's chance range."""
CODE = ("evals/judges.py", "evals/labels.py", "evals/labelset.py", "studio/scoring/*.py")


class LabelsUnusable(Exception):
    """The labels cannot be analysed (the message says why): no report is written."""


class NotEnoughLabels(LabelsUnusable):
    """The labels cannot support the analysis yet (the message says what is missing)."""


# =========================================================================== metrics


def auc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    """Area under the ROC curve: P(score of a positive > score of a negative), ties half
    (Mann-Whitney). NaN when a class is empty."""
    pos = [s for s, y in zip(scores, labels, strict=True) if y]
    neg = [s for s, y in zip(scores, labels, strict=True) if not y]
    if not pos or not neg:
        return math.nan
    ranked = sorted(scores)
    # average rank per value (1-based), then the rank-sum statistic
    rank: dict[float, float] = {}
    i = 0
    while i < len(ranked):
        j = i
        while j + 1 < len(ranked) and ranked[j + 1] == ranked[i]:
            j += 1
        rank[ranked[i]] = (i + j) / 2 + 1
        i = j + 1
    r_pos = sum(rank[s] for s in pos)
    return (r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Cohen's kappa of two raters over the same items (NaN when chance agreement is 1)."""
    if len(a) != len(b):
        raise ValueError("two raters over the same items")
    n = len(a)
    if n == 0:
        return math.nan
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[k] * cb[k] for k in ca.keys() | cb.keys()) / (n * n)
    if expected >= 1.0:
        return math.nan
    return (observed - expected) / (1.0 - expected)


def confusion(pred: Sequence[bool], truth: Sequence[bool]) -> dict[str, int]:
    out = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    for p, t in zip(pred, truth, strict=True):
        out[("t" if p == t else "f") + ("p" if p else "n")] += 1
    return out


def balanced_accuracy(pred: Sequence[bool], truth: Sequence[bool]) -> float:
    c = confusion(pred, truth)
    pos, neg = c["tp"] + c["fn"], c["tn"] + c["fp"]
    if not pos or not neg:
        return math.nan
    return (c["tp"] / pos + c["tn"] / neg) / 2


def best_threshold(scores: Sequence[float], labels: Sequence[bool]) -> tuple[float, float]:
    """The threshold (pass when score >= it) with the highest balanced accuracy on these
    very items, and that accuracy: **in-sample**. Candidates are the midpoints between
    distinct scores (and +-inf)."""
    values = sorted(set(scores))
    cuts = [-math.inf] + [(x + y) / 2 for x, y in itertools.pairwise(values)]
    cuts.append(math.inf)
    best = (math.nan, -1.0)
    for cut in cuts:
        acc = balanced_accuracy([s >= cut for s in scores], labels)
        if not math.isnan(acc) and acc > best[1]:
            best = (cut, acc)
    return best


def cluster_bootstrap(
    stat: Callable[[Sequence[int]], float],
    groups: Sequence[str],
    *,
    reps: int = BOOTSTRAP_REPS,
    seed: int = 0,
) -> tuple[float, float, int]:
    """95% percentile interval of ``stat(indices)`` over resamples of whole groups (with
    replacement), and how many resamples gave a number (a resample with one class only
    gives NaN for an AUC and is left out)."""
    by_group: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        by_group[g].append(i)
    names = sorted(by_group)
    rng = random.Random(seed)
    values = []
    for _ in range(reps):
        idx = [i for g in rng.choices(names, k=len(names)) for i in by_group[g]]
        v = stat(idx)
        if not math.isnan(v):
            values.append(v)
    if not values:
        return math.nan, math.nan, 0
    values.sort()
    lo = values[int(0.025 * (len(values) - 1))]
    hi = values[math.ceil(0.975 * (len(values) - 1))]
    return lo, hi, len(values)


def grouped_folds(groups: Sequence[str], k: int = FOLDS) -> list[list[int]]:
    """``k`` folds of item indices; every group's items in one fold. Deterministic:
    groups by size (largest first, then name) each go to the fold with the fewest items
    so far. With fewer groups than ``k``, one fold per group."""
    by_group: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        by_group[g].append(i)
    k = min(k, len(by_group))
    if k < 2:
        raise ValueError("grouped cross-validation needs at least two groups")
    folds: list[list[int]] = [[] for _ in range(k)]
    for g in sorted(by_group, key=lambda g: (-len(by_group[g]), g)):
        target = min(range(k), key=lambda f: (len(folds[f]), f))
        folds[target] += by_group[g]
    return [sorted(f) for f in folds]


# =========================================================================== features


def item_scores(item: LabelItem) -> Any:
    if item.current is None:
        raise ValueError(f"{item.id} has no current scores")
    return scores_from_json(item.current.scores)


def item_features(item: LabelItem) -> dict[str, float]:
    """The gate features of the item's current scores and the extra ones (missing extra
    values imputed: rank 0.5 and margin 0 for a one-shot storyboard; box share 0 for a
    character not detected, 1 when no character is expected)."""
    out = features_of(item_scores(item))
    extra = item.current.extra if item.current else {}
    rank, margin, box = (extra.get(k) for k in EXTRA_FEATURES)
    out["alignment_rank"] = 0.5 if rank is None else float(rank)
    out["alignment_margin"] = 0.0 if margin is None else float(margin)
    if box is not None:
        out["min_box_fraction"] = float(box)
    else:
        out["min_box_fraction"] = 1.0 if not item.characters else 0.0
    return out


FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "gate": FEATURES,
    "gate+relative": FEATURES + EXTRA_FEATURES,
}


# =========================================================================== models


def make_model(kind: str) -> Any:
    """A fresh scikit-learn model (``judge`` extra): ``logistic`` or ``gbm``."""
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "logistic":
        return Pipeline(
            [("scale", StandardScaler()), ("lr", LogisticRegression(C=1.0, max_iter=2000))]
        )
    if kind == "gbm":
        return GradientBoostingClassifier(
            n_estimators=100,
            max_depth=2,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=5,
            random_state=0,
        )
    raise ValueError(f"unknown judge model {kind!r}")


MODELS = ("logistic", "gbm")


def fit_model(kind: str, x: Sequence[Sequence[float]], y: Sequence[bool]) -> Any:
    model = make_model(kind)
    model.fit([list(r) for r in x], [int(v) for v in y])
    return model


def _proba(model: Any, x: Sequence[Sequence[float]]) -> list[float]:
    return [float(p) for p in model.predict_proba([list(r) for r in x])[:, 1]]


@dataclass
class CrossValidated:
    """Out-of-fold results of one model on one feature set."""

    model: str
    features: tuple[str, ...]
    probability: list[float]
    """Out-of-fold P(acceptable) per item."""
    decision: list[bool]
    """Out-of-fold pass / fail at each fold's own operating point."""
    fold: list[int]
    thresholds: list[float]
    """Each fold's operating point (chosen on its training items)."""


def cross_validate(
    kind: str,
    x: Sequence[Sequence[float]],
    y: Sequence[bool],
    groups: Sequence[str],
    *,
    features: tuple[str, ...] = FEATURES,
    k: int = FOLDS,
) -> CrossValidated:
    """Grouped k-fold cross-validation (see the module docstring)."""
    n = len(y)
    prob, dec, fold = [math.nan] * n, [False] * n, [-1] * n
    thresholds = []
    for f, test in enumerate(grouped_folds(groups, k)):
        held = set(test)
        train = [i for i in range(n) if i not in held]
        ty = [y[i] for i in train]
        if len(set(ty)) < 2:  # one class only: predict its rate
            rate = sum(ty) / len(ty)
            p_test, cut = [rate] * len(test), 0.5
        else:
            model = fit_model(kind, [x[i] for i in train], ty)
            p_train = _proba(model, [x[i] for i in train])
            cut, _ = best_threshold(p_train, ty)
            p_test = _proba(model, [x[i] for i in test])
        thresholds.append(cut)
        for i, p in zip(test, p_test, strict=True):
            prob[i], dec[i], fold[i] = p, p >= cut, f
    return CrossValidated(kind, features, prob, dec, fold, thresholds)


def export_judge(
    model: Any,
    kind: str,
    features: tuple[str, ...],
    threshold: float,
    x: Sequence[Sequence[float]],
    trained: Mapping[str, Any],
) -> JudgeModel:
    """A fitted scikit-learn model as a :class:`~studio.scoring.judge.JudgeModel` (JSON,
    pure-Python inference; ``x``: training rows, used to read the boosting's initial
    log-odds through the public ``decision_function``)."""
    if kind == "logistic":
        scale, lr = model.named_steps["scale"], model.named_steps["lr"]
        return JudgeModel(
            kind="logistic",
            features=features,
            threshold=threshold,
            intercept=float(lr.intercept_[0]),
            coef=tuple(float(c) for c in lr.coef_[0]),
            mean=tuple(float(m) for m in scale.mean_),
            scale=tuple(float(s) for s in scale.scale_),
            trained=dict(trained),
        )
    trees = []
    for est in model.estimators_[:, 0]:
        t = est.tree_
        trees.append(
            Tree(
                feature=tuple(int(v) for v in t.feature),
                threshold=tuple(float(v) for v in t.threshold),
                left=tuple(int(v) for v in t.children_left),
                right=tuple(int(v) for v in t.children_right),
                value=tuple(float(v) for v in t.value[:, 0, 0]),
            )
        )
    row = [list(x[0])]
    lr_ = float(model.learning_rate)
    init = float(model.decision_function(row)[0]) - lr_ * sum(t.predict(row[0]) for t in trees)
    return JudgeModel(
        kind="gbm",
        features=features,
        threshold=threshold,
        intercept=init,
        learning_rate=lr_,
        trees=tuple(trees),
        trained=dict(trained),
    )


# =========================================================================== calibration


@dataclass
class Rater:
    name: str
    decisions: dict[str, bool]
    note: str = ""


@dataclass
class Calibration:
    """Agreement of raters with the human "acceptable" label (Cohen's kappa)."""

    human: dict[str, bool]
    """item id -> acceptable (the counting hand label)."""
    groups: dict[str, str]
    """item id -> story group (for the cluster bootstrap)."""
    raters: list[Rater] = field(default_factory=list)

    def add_rater(self, name: str, decisions: Mapping[str, bool], note: str = "") -> None:
        """One more rater: its pass / fail per item id (items it did not rate are left
        out of its row; its denominator says how many it shares with the human)."""
        unknown = set(decisions) - set(self.human)
        if unknown:
            raise ValueError(f"{name}: items without a human label: {sorted(unknown)[:3]}")
        self.raters.append(Rater(name, dict(decisions), note))

    def row(self, rater: Rater) -> dict[str, Any]:
        items = sorted(rater.decisions)
        h = [self.human[i] for i in items]
        r = [rater.decisions[i] for i in items]
        g = [self.groups[i] for i in items]
        kappa = cohen_kappa(h, r)
        lo, hi, valid = cluster_bootstrap(
            lambda idx: cohen_kappa([h[i] for i in idx], [r[i] for i in idx]), g
        )
        return {
            "rater": rater.name,
            "n": len(items),
            "agree": sum(a == b for a, b in zip(h, r, strict=True)),
            "kappa": kappa,
            "kappa_ci": [lo, hi],
            "bootstrap_valid": valid,
            "confusion": confusion(r, h),
            "pass_rate": sum(r) / len(r) if r else math.nan,
            "note": rater.note,
        }

    def rows(self) -> list[dict[str, Any]]:
        return [self.row(r) for r in self.raters]


# =========================================================================== the analysis


def _fmt(x: float, digits: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def _ci(lo: float, hi: float) -> str:
    return f"[{_fmt(lo)}, {_fmt(hi)}]"


def _rate(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else "0/0"


def _conf(c: Mapping[str, int]) -> str:
    return f"TP {c['tp']} FP {c['fp']} FN {c['fn']} TN {c['tn']}"


@dataclass
class _Data:
    labelset: LabelSet
    labels: dict[str, Label]
    items: list[LabelItem]
    y: list[bool]
    groups: list[str]
    feats: list[dict[str, float]]
    other_version: int = 0
    """Items whose counting label was made on another version of the set (left out)."""


def _gate_passed(scores: Any, cfg: GateConfig) -> tuple[bool, set[str]]:
    v = gate([scores], cfg).verdicts[0]
    return v.passed, {f.check for f in v.failures}


def _single_metrics(d: _Data) -> tuple[Table, list[dict[str, Any]]]:
    cfg = GateConfig()
    specs = [
        ("alignment (SigLIP 2 probability)", "alignment_logit", None, _logit(cfg.min_alignment)),
        ("identity ratio, lowest character", "identity_min", "chars", cfg.min_character_ratio),
        ("style ratio (CSD)", "style_ratio", None, cfg.min_style_ratio),
        ("aesthetic (LAION)", "aesthetic", None, None),
        ("detected share", "detected_share", "chars", None),
        ("alignment rank among the storyboard's prompts (not in the gate)", "alignment_rank",
         None, None),
        ("alignment logit margin over the best other prompt (not in the gate)",
         "alignment_margin", None, None),
    ]  # fmt: skip
    rows, out = [], []
    for title, key, only, current in specs:
        idx = [i for i, it in enumerate(d.items) if only != "chars" or it.characters]
        s = [d.feats[i][key] for i in idx]
        y = [d.y[i] for i in idx]
        g = [d.groups[i] for i in idx]
        a = auc(s, y)
        lo, hi, _ = cluster_bootstrap(
            lambda ix, s=s, y=y: auc([s[i] for i in ix], [y[i] for i in ix]), g
        )
        if current is not None:
            pred = [v >= current for v in s]
            at_current = (
                f"{_fmt(balanced_accuracy(pred, y))} / kappa {_fmt(cohen_kappa(pred, y))}; "
                f"{_conf(confusion(pred, y))}"
            )
        else:
            at_current = "no threshold in the gate"
        cut, acc = best_threshold(s, y)
        shown_cut = (
            1 / (1 + math.exp(-cut)) if key == "alignment_logit" and math.isfinite(cut) else cut
        )
        rows.append(
            [title, str(len(s)), f"{_fmt(a)} {_ci(lo, hi)}", at_current,
             f"{_fmt(shown_cut)} -> {_fmt(acc)}"]
        )  # fmt: skip
        out.append(
            {"metric": key, "n": len(s), "auc": a, "auc_ci": [lo, hi], "best_threshold": shown_cut,
             "best_balanced_accuracy_in_sample": acc}
        )  # fmt: skip
    table = Table(
        "Single metrics against the human 'acceptable'",
        ["metric", "n", "AUC [95% CI]", "at the gate's threshold: balanced acc. / kappa; "
         "confusion", "best threshold (IN-SAMPLE) -> balanced acc."],
        rows,
        note=(
            "Denominator n: labelled items the metric applies to (identity and detection: "
            "items that expect a character). AUC needs no threshold and no fitting (higher "
            "is taken as better beforehand). The best threshold is read off these same "
            "labels: in-sample and optimistic, not a validated threshold. Alignment's best "
            "threshold is shown as a probability. CI: cluster bootstrap over story groups."
        ),
    )  # fmt: skip
    return table, out


def _strata_table(d: _Data, current: Mapping[str, bool]) -> Table:
    by: dict[str, list[int]] = defaultdict(list)
    for i, it in enumerate(d.items):
        by[it.stratum].append(i)
    rows = []
    for name in sorted(by):
        ix = by[name]
        rows.append(
            [name, str(len(ix)), _rate(sum(d.y[i] for i in ix), len(ix)),
             _rate(sum(current[d.items[i].id] for i in ix), len(ix))]
        )  # fmt: skip
    return Table(
        "Human 'acceptable' by sampling stratum",
        [
            "stratum (era / current gate outcome)",
            "labelled",
            "human accepts",
            "current gate passes",
        ],
        rows,
        note=(
            "The set over-samples gate failures on purpose (evals/labelset_build.py), so pass "
            "and acceptance rates in this report are rates of the label set, not of the "
            "pipeline's output. Era: the identity features the candidate was gated with."
        ),
    )


def _logit(p: float) -> float:
    q = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(q / (1 - q))


def _per_question(d: _Data) -> tuple[list[Table], dict[str, Any]]:
    cfg = GateConfig()
    tables, summary = [], {}
    # alignment
    al = [d.labels[it.id].alignment for it in d.items]
    p = [item_scores(it).alignment for it in d.items]
    rank = [f["alignment_rank"] for f in d.feats]
    counts = Counter(al)
    yes_no = [i for i, a in enumerate(al) if a != "partly"]
    rows = [
        ["human answers yes / partly / no",
         f"{counts['yes']} / {counts['partly']} / {counts['no']}"],
        ["AUC of the alignment score, yes vs no (partly left out)",
         f"{_fmt(auc([p[i] for i in yes_no], [al[i] == 'yes' for i in yes_no]))} "
         f"(n={len(yes_no)})"],
        ["AUC of the alignment score, yes or partly vs no",
         f"{_fmt(auc(p, [a != 'no' for a in al]))} (n={len(al)})"],
        ["AUC of the own-prompt rank, yes or partly vs no",
         f"{_fmt(auc(rank, [a != 'no' for a in al]))} (n={len(al)})"],
    ]  # fmt: skip
    check = [v >= cfg.min_alignment for v in p]
    human = [a != "no" for a in al]
    rows.append(
        [f"gate check (>= {cfg.min_alignment}) vs human 'not no': kappa; confusion",
         f"{_fmt(cohen_kappa(check, human))}; {_conf(confusion(check, human))} (n={len(al)})"]
    )  # fmt: skip
    fn = sum(1 for c, h, a in zip(check, human, al, strict=True) if not c and a == "yes")
    rows.append(
        ["failed the alignment check but the human says it shows the prompt (yes)",
         _rate(fn, counts["yes"])]
    )  # fmt: skip
    tables.append(
        Table(
            "Question 1: does the image show what the prompt describes",
            ["measure", "value"],
            rows,
            note="Denominators in each row; the alignment score is the current SigLIP 2 one.",
        )
    )
    summary["alignment_answers"] = dict(counts)
    # identity
    pairs = []
    for it in d.items:
        sc = item_scores(it)
        lab = d.labels[it.id]
        for ch in sc.characters:
            pairs.append((it, ch, lab.identity.get(ch.name)))
    rows = []
    answers = Counter(a for _, _, a in pairs)
    rows.append(
        ["human answers yes / no / not in the frame (character-items)",
         f"{answers['yes']} / {answers['no']} / {answers['absent']}"]
    )  # fmt: skip
    for title, sel in (
        ("all shots", lambda it: True),
        ("close-ups", lambda it: it.scale == "close"),
        ("medium and wide shots", lambda it: it.scale != "close"),
    ):
        sub = [(it, ch, a) for it, ch, a in pairs if a in ("yes", "no") and sel(it)]
        r = [ch.ratio for _, ch, _ in sub]
        h = [a == "yes" for _, _, a in sub]
        chk = [v >= cfg.min_character_ratio for v in r]
        rows.append(
            [f"{title}: AUC of the ratio; check (>= {cfg.min_character_ratio}x) kappa; "
             "same character but failed",
             f"{_fmt(auc(r, h))}; {_fmt(cohen_kappa(chk, h))}; "
             f"{_rate(sum(1 for c, y in zip(chk, h, strict=True) if y and not c), sum(h))} "
             f"(n={len(sub)})"]
        )  # fmt: skip
    det = [ch.detected for _, ch, a in pairs if a]
    present = [a != "absent" for _, _, a in pairs if a]
    rows.append(
        ["detector found it vs human 'in the frame': kappa; confusion",
         f"{_fmt(cohen_kappa(det, present))}; {_conf(confusion(det, present))} (n={len(det)})"]
    )  # fmt: skip
    tables.append(
        Table(
            "Question 2: is it the same character as the references",
            ["measure", "value"],
            rows,
            note=(
                "One row per (item, expected character); 'not in the frame' answers are left "
                "out of the identity rows and used for the detector row. Close-up: the "
                "storyboard framing or the prompt says close-up."
            ),
        )
    )
    summary["identity_answers"] = dict(answers)
    return tables, summary


def _load(labelset_path: Path, labels_path: Path, labeller: str | None) -> _Data:
    labelset = load_labelset(labelset_path)
    try:
        all_labels = load_hand_labels(labels_path)
        counting = latest(all_labels, labeller)
    except ValueError as exc:  # LabelFileError included
        raise LabelsUnusable(f"{exc}; no report written") from exc
    if not all_labels:
        raise NotEnoughLabels(
            f"no hand labels yet in {labels_path}: run the labelling session first "
            "(docs/labelling-and-judges.md); no report written"
        )
    stamp = f"v{labelset.version}:{labelset.fingerprint()}"
    other = sum(v.labelset != stamp for v in counting.values())
    counting = {k: v for k, v in counting.items() if v.labelset == stamp}
    elsewhere = (
        f" ({other} item(s) labelled on another version of the label set, not {stamp}, "
        "are not counted)"
        if other
        else ""
    )
    problems = check_against(counting, labelset)
    if problems:
        raise LabelsUnusable(
            "labels that do not fit the label set: "
            + "; ".join(problems[:5])
            + "; no report written"
        )
    items = [it for it in labelset.items if it.id in counting]
    y = [counting[it.id].acceptable == "yes" for it in items]
    if len(items) < MIN_LABELS or min(sum(y), len(y) - sum(y)) < MIN_PER_CLASS:
        raise NotEnoughLabels(
            f"{len(items)} labelled items of {len(labelset.items)} ({sum(y)} acceptable): "
            f"the analysis needs at least {MIN_LABELS}, with {MIN_PER_CLASS} of each answer"
            f"{elsewhere}; no report written"
        )
    return _Data(
        labelset=labelset,
        labels=counting,
        items=items,
        y=y,
        groups=[it.source.group for it in items],
        feats=[item_features(it) for it in items],
        other_version=other,
    )


def permutation_null(
    kind: str,
    x: Sequence[Sequence[float]],
    y: Sequence[bool],
    groups: Sequence[str],
    *,
    reps: int = NULL_REPS,
    seed: int = 0,
) -> tuple[float, float, list[float]]:
    """The chance range of the out-of-fold AUC: the 2.5-97.5% range of the grouped CV's
    AUC over ``reps`` random permutations of the labels (the whole fit and fold
    thresholds rerun each time, so refit variance is in it), and the AUCs."""
    rng = random.Random(seed)
    values = []
    for _ in range(reps):
        perm = list(y)
        rng.shuffle(perm)
        res = cross_validate(kind, x, perm, groups)
        a = auc(res.probability, perm)
        if not math.isnan(a):
            values.append(a)
    if not values:
        return math.nan, math.nan, []
    s = sorted(values)
    return s[int(0.025 * (len(s) - 1))], s[math.ceil(0.975 * (len(s) - 1))], values


def judges_report(
    d: _Data,
    *,
    labels_path: Path,
    save_judge: Path | None = None,
    judge_model: str = "logistic",
    null_reps: int = NULL_REPS,
    vlm_verdicts: Path | None = None,
    vlm_model: str | None = None,
) -> EvalReport:
    """The report (and, with ``save_judge``, the fitted gate-feature judge saved there).
    ``vlm_verdicts`` / ``vlm_model``: whose stored VLM verdicts become raters (default:
    :data:`evals.vlm_judge.VERDICTS_PATH` and the live run's model)."""
    labeller = next(iter(d.labels.values())).labeller
    n, pos = len(d.y), sum(d.y)
    n_groups = len(set(d.groups))
    tables: list[Table] = []
    summary: dict[str, Any] = {"items": n, "acceptable": pos, "groups": n_groups}
    # ---- learned judge
    cv: dict[tuple[str, str], CrossValidated] = {}
    rows = []
    for fs_name, fs in FEATURE_SETS.items():
        x = [[f[k] for k in fs] for f in d.feats]
        for kind in MODELS:
            res = cross_validate(kind, x, d.y, d.groups, features=fs)
            cv[(fs_name, kind)] = res
            a = auc(res.probability, d.y)
            lo, hi, _ = cluster_bootstrap(
                lambda ix, r=res: auc([r.probability[i] for i in ix], [d.y[i] for i in ix]),
                d.groups,
            )
            if null_reps > 0:
                n_lo, n_hi, _ = permutation_null(kind, x, d.y, d.groups, reps=null_reps)
                chance = _ci(n_lo, n_hi)
                summary[f"auc_null:{kind}:{fs_name}"] = [n_lo, n_hi]
            else:
                chance = "not computed"
            rows.append(
                [f"{kind} on {fs_name} features", f"{_fmt(a)} {_ci(lo, hi)}", chance,
                 _fmt(balanced_accuracy(res.decision, d.y)),
                 _fmt(cohen_kappa(res.decision, d.y)), _conf(confusion(res.decision, d.y)),
                 ", ".join(_fmt(t, 2) for t in res.thresholds)]
            )  # fmt: skip
            summary[f"auc:{kind}:{fs_name}"] = a
            summary[f"auc_ci:{kind}:{fs_name}"] = [lo, hi]
    tables.append(
        Table(
            "Learned judge: grouped cross-validation",
            ["model", "AUC out of fold [95% CI]",
             f"chance range of the AUC ({null_reps} label permutations)", "balanced acc.",
             "kappa",
             "confusion at the fold's operating point", "fold thresholds"],
            rows,
            note=(
                f"Denominator: {n} labelled items ({pos} acceptable, {n - pos} not) in "
                f"{n_groups} story groups, {min(FOLDS, n_groups)} folds; a group's items are "
                "all in one fold. Every number here is out of fold: each item's probability "
                "comes from a model that never saw its story, and each fold's threshold "
                "(maximum balanced accuracy) was chosen on that fold's training items only. "
                "CI: cluster bootstrap over story groups (2000 resamples) of the fixed "
                "out-of-fold predictions: the fold models are not refitted, so the interval "
                "leaves out refit variance and is too narrow (on uninformative labels it "
                "excludes 0.5 more often than 5% of the time). Read 'better than chance' "
                "against the chance range instead: the same grouped CV, refitted on randomly "
                "permuted labels; out-of-fold AUC on uninformative labels sits somewhat "
                "below 0.5, which the range shows. 'gate' features: "
                f"{', '.join(FEATURES)}; 'relative' adds {', '.join(EXTRA_FEATURES)}."
            ),
        )
    )  # fmt: skip
    t, metric_summary = _single_metrics(d)
    tables.append(t)
    summary["single_metrics"] = metric_summary
    # ---- calibration
    cal = Calibration(
        human={it.id: y for it, y in zip(d.items, d.y, strict=True)},
        groups={it.id: it.source.group for it in d.items},
    )
    current = {it.id: _gate_passed(item_scores(it), GateConfig())[0] for it in d.items}
    cal.add_rater(
        "current gate (default thresholds, current scores)",
        current,
        "its 0.8x identity threshold was read off keyframe images of the same eval store "
        "and runs most items come from: partly in-sample for the images",
    )
    stored = {it.id: it.stored.passed for it in d.items}
    cal.add_rater("gate as it ran (scores and thresholds of the time)", stored,
                  "identity on DINOv2 at 0.6x before 2026-11-27 ~21:40")  # fmt: skip
    for (fs_name, kind), res in cv.items():
        cal.add_rater(
            f"learned judge: {kind} on {fs_name} features (out of fold)",
            {it.id: dec for it, dec in zip(d.items, res.decision, strict=True)},
        )
    from evals import vlm_judge  # imports this module

    for name, decisions, note in vlm_judge.vlm_raters(
        d.items,
        labelset=d.labelset,
        path=vlm_verdicts or vlm_judge.VERDICTS_PATH,
        model=vlm_model or vlm_judge.DEFAULT_MODEL_ID,
    ):
        cal.add_rater(name, decisions, note)
    cal_rows = cal.rows()
    tables.append(
        Table(
            "Calibration: Cohen's kappa against the human 'acceptable'",
            ["rater", "n", "agree", "kappa [95% CI]", "rater passes",
             "confusion (rater vs human)", "note"],
            [[r["rater"], str(r["n"]), _rate(r["agree"], r["n"]), f"{_fmt(r['kappa'])} "
              f"{_ci(*r['kappa_ci'])}", _fmt(r["pass_rate"], 2), _conf(r["confusion"]),
              r["note"] or ""]
             for r in cal_rows],
            note=(
                "Kappa 0: chance agreement, 1: perfect. The learned judges' kappa intervals "
                "hold the fold models fixed (no refit variance): too narrow, as in the "
                "learned-judge table. TP: the rater passes and the human "
                "accepts; FP: the rater passes what the human rejects. CI: cluster bootstrap "
                "over story groups."
            ),
        )
    )  # fmt: skip
    summary["calibration"] = cal_rows
    tables.append(_strata_table(d, current))
    qt, qs = _per_question(d)
    tables += qt
    summary.update(qs)
    # ---- what would change in the gate
    best = cv[("gate", judge_model)]
    gate_pass = [current[it.id] for it in d.items]
    flips = Counter(
        (g, j, h) for g, j, h in zip(gate_pass, best.decision, d.y, strict=True) if g != j
    )
    rows = [
        [
            f"current gate {'passes' if g else 'fails'}, judge {'passes' if j else 'fails'}",
            str(sum(v for (gg, jj, _), v in flips.items() if (gg, jj) == (g, j))),
            str(flips[(g, j, True)]),
            str(flips[(g, j, False)]),
        ]
        for g, j in ((True, False), (False, True))
    ]
    tables.append(
        Table(
            f"What would change in the gate ({judge_model} on gate features, out of fold)",
            ["candidates where they disagree", "n", "human accepts", "human rejects"],
            rows,
            note=(
                f"Denominator: the {n} labelled items. The judge is off by default "
                "(GateConfig(judge=None)); to try it: python -m evals.run judges "
                "--save-judge PATH, then GateConfig(judge=studio.scoring.load_judge(PATH)). "
                "The single-metric table's in-sample best thresholds say where each check's "
                "threshold would move if fitted on these labels."
            ),
        )
    )
    # ---- the saved judge
    secs = sorted(lab.seconds for lab in d.labels.values() if lab.seconds is not None)
    timing = (
        f"median {secs[len(secs) // 2]:.1f} s, 90th percentile "
        f"{secs[min(len(secs) - 1, int(0.9 * len(secs)))]:.1f} s per item over {len(secs)} "
        f"items (the page's clock, counting answers), about {sum(secs) / 60:.0f} min in all"
        if secs
        else "not recorded"
    )
    summary["labelling_seconds"] = {"n": len(secs), "total": sum(secs)}
    notes = [
        f"Labels: {labels_path.name}, labeller {labeller!r}, the latest answer per item "
        f"counts (the file keeps every earlier one). Labelling time: {timing}."
        + (
            f" {d.other_version} item(s) labelled on another version of the label set are left out."
            if d.other_version
            else ""
        ),
        "Features are the current re-scoring of each image (one scorer stack for every "
        "item); 'gate as it ran' uses the scores stored when it was gated.",
        "The current gate's identity threshold (0.8x) was chosen on keyframe images of "
        "the keyframes eval and live runs (studio/scoring/gate.py), the store most of these "
        "items come from: its agreement here is partly in-sample with respect to the "
        "images (not to the human labels).",
        "Order-swap bias applies to the VLM judge, which sees ordered images (reference and "
        "candidate): its rows here use stored verdicts (evals/vlm_judge.py; none: no rows), "
        "and its flip rates are in the vlm-judge report.",
    ]
    if save_judge is not None:
        fs = FEATURE_SETS["gate"]
        x = [[f[k] for k in fs] for f in d.feats]
        model = fit_model(judge_model, x, d.y)
        cut, _ = best_threshold(_proba(model, x), d.y)
        cut = min(max(cut, 0.0), 1.0)
        judge = export_judge(
            model, judge_model, fs, cut, x,
            {"labelset": f"v{d.labelset.version}:{d.labelset.fingerprint()}",
             "labeller": labeller, "n": n, "acceptable": pos,
             "date": datetime.now(UTC).strftime("%Y-%m-%d"),
             "cv_auc": summary[f"auc:{judge_model}:gate"],
             "threshold_rule": "max balanced accuracy, in-sample on all labelled items"},
        )  # fmt: skip
        judge.save(save_judge)
        notes.append(
            f"Fitted judge ({judge_model}, all {n} items, threshold {cut:.3f}) saved to "
            f"{save_judge}."
        )
    cases = [
        {"item": it.id, "group": it.source.group, "stratum": it.stratum, "acceptable": y,
         "current_gate": current[it.id], "stored_gate": it.stored.passed,
         **{f"oof:{k}:{fs}": round(r.probability[i], 6) for (fs, k), r in cv.items()}}
        for i, (it, y) in enumerate(zip(d.items, d.y, strict=True))
    ]  # fmt: skip
    return EvalReport(
        eval="judges",
        title=f"Judge calibration and the learned consistency judge: labels by {labeller!r}",
        subject=f"{labeller}-labels-v{d.labelset.version}",
        stamp={
            "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "label set": f"{d.labelset.name} v{d.labelset.version} "
            f"({len(d.labelset.items)} items, fingerprint {d.labelset.fingerprint()})",
            "labels": f"{n} of {len(d.labelset.items)} items labelled by {labeller!r}",
            "gate": GateConfig().as_json(),
            "models": "logistic regression (standardised, C=1) and gradient boosting "
            "(100 trees, depth 2, learning rate 0.05, subsample 0.8), scikit-learn",
            "code": source_hash(CODE),
        },
        tables=tables,
        summary=summary,
        cases=cases,
        notes=notes,
    )


def run_judges(
    *,
    labelset_path: Path = MANIFEST_PATH,
    labels_path: Path = LABELS_PATH,
    labeller: str | None = None,
    save_judge: Path | None = None,
    judge_model: str = "logistic",
    null_reps: int = NULL_REPS,
    vlm_verdicts: Path | None = None,
    vlm_model: str | None = None,
) -> EvalReport:
    """Load, check and analyse; :class:`LabelsUnusable` (:class:`NotEnoughLabels` when
    there are too few) when there is nothing to report."""
    d = _load(labelset_path, labels_path, labeller)
    return judges_report(
        d,
        labels_path=labels_path,
        save_judge=save_judge,
        judge_model=judge_model,
        null_reps=null_reps,
        vlm_verdicts=vlm_verdicts,
        vlm_model=vlm_model,
    )
