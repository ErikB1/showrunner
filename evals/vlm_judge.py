"""The VLM judge on the keyframe label set: verdicts, order-swap bias, agreement with the gate.

::

    # judge the items without a stored verdict (media extra, GPU), then report
    python -m evals.run vlm-judge --vlm-run [--vlm-limit N]
    # report from the stored verdicts only (no model; the offline install)
    uv run python -m evals.run vlm-judge

The judge (:mod:`studio.scoring.vlm`) answers the labelling page's questions on each
item of the label set (:mod:`evals.labelset`). Its verdicts are stored durably next to the
manifest, ``evals/datasets/keyframe-labels/vlm-verdicts.jsonl``, one line per judged item
(every call's raw reply and parse), keyed by the item, the model id (with its revision),
:data:`studio.scoring.vlm.RUBRIC_HASH` and a hash of the item's inputs (prompt, candidate
and reference digests): a verdict made with another prompt, model or input is never
reused. Lines are only appended; the latest line per key counts.

The report (``evals/reports/vlm-judge-<model>-<date>.md``) says how many items were judged,
the answer distribution per question, how many replies were unparseable (left out of
every rate, never mapped to an answer), the order-swap check (two real calls per ordered
image pair: flip rate, and the answer rate per order), and the VLM's agreement with the
current gate, **a descriptive number, not a calibration**: the gate is itself
uncalibrated. Cohen's kappa against the hand labels is :mod:`evals.judges`' job: once
``labels.jsonl`` exists, ``python -m evals.run judges`` adds the VLM's stored verdicts as
raters (:func:`vlm_raters`). Trial labels (``labels-trial.jsonl``, all ``test: true``)
are never read here.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.judges import auc, cohen_kappa, confusion
from evals.labels import LABELS_PATH
from evals.labelset import LABELSET_DIR, MANIFEST_PATH, LabelItem, LabelSet, images_dir
from evals.labelset import load_labelset as _load_labelset
from evals.report import ROOT, EvalReport, Table, source_hash
from studio.scoring import GateConfig, gate
from studio.scoring.vlm import (
    RUBRIC_HASH,
    Call,
    CharacterRef,
    InternVLModel,
    ItemVerdict,
    VlmJudge,
)
from studio.stages.keyframes import scores_from_json

__all__ = [
    "DEFAULT_MODEL_ID",
    "VERDICTS_PATH",
    "NoVerdicts",
    "StoredVerdict",
    "append_verdict",
    "inputs_hash",
    "judge_labelset",
    "load_verdicts",
    "read_image",
    "reference_digest",
    "vlm_judge_report",
    "vlm_raters",
    "wilson",
]

VERDICTS_PATH = LABELSET_DIR / "vlm-verdicts.jsonl"
DEFAULT_MODEL_ID = InternVLModel("cuda").model_id
"""The live run's model key: InternVL3-1B-hf at its revision, bfloat16 on CUDA, and the hash
of the wrapper's code (constructing it imports nothing heavy)."""


class NoVerdicts(Exception):
    """No stored verdict for this model and rubric: nothing to report (the message says
    how to make them)."""


def read_image(root: Path, digest: str) -> bytes:
    """``<root>/<digest>.png``, refused unless its sha256 is ``digest``."""
    data = (root / f"{digest}.png").read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{root / f'{digest}.png'}: bytes do not match the digest")
    return data


CODE = ("evals/vlm_judge.py", "studio/scoring/vlm.py")


def reference_digest(item: LabelItem, name: str) -> str:
    """The one reference image the judge sees for a character: the first one the labelling
    page shows (the conditioning image, else the first scoring reference)."""
    ch = next(c for c in item.characters if c.name == name)
    return ch.conditioning or ch.references[0]


def inputs_hash(item: LabelItem) -> str:
    """sha256 (12 hex) of what the judge is given for ``item``: prompt, candidate digest,
    each character's name and reference digest."""
    payload = {
        "prompt": item.prompt,
        "candidate": item.digest,
        "references": [[c.name, reference_digest(item, c.name)] for c in item.characters],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


@dataclass(frozen=True)
class StoredVerdict:
    item: str
    model: str
    rubric: str
    inputs: str
    at: str
    seconds: float
    verdict: ItemVerdict

    def as_json(self) -> dict[str, Any]:
        return {
            "item": self.item,
            "model": self.model,
            "rubric": self.rubric,
            "inputs": self.inputs,
            "at": self.at,
            "seconds": round(self.seconds, 3),
            "calls": [c.as_json() for c in self.verdict.calls],
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> StoredVerdict:
        return cls(
            item=d["item"],
            model=d["model"],
            rubric=d["rubric"],
            inputs=d["inputs"],
            at=d["at"],
            seconds=float(d["seconds"]),
            verdict=ItemVerdict(tuple(Call.from_json(c) for c in d["calls"])),
        )


def append_verdict(path: Path, verdict: StoredVerdict) -> None:
    """Append one line (exclusive lock, flushed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(json.dumps(verdict.as_json(), sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def load_verdicts(
    path: Path, labelset: LabelSet, *, model: str = DEFAULT_MODEL_ID, rubric: str = RUBRIC_HASH
) -> dict[str, StoredVerdict]:
    """item id -> the latest stored verdict for this model, rubric and the item's current
    inputs (lines for other models, rubrics, inputs or unknown items are skipped)."""
    if not path.exists():
        return {}
    out: dict[str, StoredVerdict] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            v = StoredVerdict.from_json(json.loads(line))
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"{path}:{n}: not a stored verdict: {exc}") from exc
        item = labelset.by_id.get(v.item)
        if item is None or v.model != model or v.rubric != rubric:
            continue
        if v.inputs != inputs_hash(item):
            continue
        out[v.item] = v
    return out


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def judge_labelset(
    judge: VlmJudge,
    labelset: LabelSet,
    *,
    path: Path = VERDICTS_PATH,
    images: Path | None = None,
    limit: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> int:
    """Judge the items without a stored verdict for ``judge.model`` and this rubric (in
    the set's fixed random order, the first ``limit`` of them counted over the whole set),
    appending each verdict as it is made. Returns how many were judged now."""
    root = images or images_dir()
    model_id = judge.model.model_id
    done = load_verdicts(path, labelset, model=model_id)
    order = labelset.order()[: limit if limit is not None else None]
    todo = [labelset.by_id[i] for i in order if i not in done]
    for n, item in enumerate(todo, 1):
        chars = [
            CharacterRef(c.name, read_image(root, reference_digest(item, c.name)))
            for c in item.characters
        ]
        t0 = time.monotonic()
        verdict = judge.judge_item(item.prompt, read_image(root, item.digest), chars)
        append_verdict(
            path,
            StoredVerdict(
                item=item.id,
                model=model_id,
                rubric=RUBRIC_HASH,
                inputs=inputs_hash(item),
                at=_now(),
                seconds=time.monotonic() - t0,
                verdict=verdict,
            ),
        )
        if progress is not None and (n % 10 == 0 or n == len(todo)):
            progress(f"vlm-judge: {n}/{len(todo)} items judged")
    return len(todo)


# =========================================================================== raters


def vlm_raters(
    items: Sequence[LabelItem],
    *,
    path: Path = VERDICTS_PATH,
    labelset: LabelSet | None = None,
    model: str = DEFAULT_MODEL_ID,
) -> list[tuple[str, dict[str, bool], str]]:
    """The VLM's "acceptable" as raters for :class:`evals.judges.Calibration`, over the
    given (labelled) items that have a stored verdict: both orders agreeing (over the
    items where they agree: a self-selected subset), the same with an inconsistent answer
    counted as "no" (every parsed item), and each order alone. Items whose answer is
    unparseable (or inconsistent, in the first) are left out of that rater (the note says
    how many). Empty when no verdict is stored."""
    ls = labelset or _load_labelset(MANIFEST_PATH)
    stored = load_verdicts(path, ls, model=model)
    wanted = [it for it in items if it.id in stored]
    if not wanted:
        return []
    short = model.split("@")[0]
    out = []
    variants: list[tuple[str, Callable[[ItemVerdict], str | None]]] = [
        ("both orders agree", lambda v: v.acceptable),
        (
            "inconsistent orders count as no",
            lambda v: "no" if v.acceptable == "inconsistent" else v.acceptable,
        ),
        ("references first", lambda v: v.acceptable_in("reference-first")),
        ("candidate first", lambda v: v.acceptable_in("candidate-first")),
    ]
    for label, get in variants:
        answers = {it.id: get(stored[it.id].verdict) for it in wanted}
        decisions = {i: a == "yes" for i, a in answers.items() if a in ("yes", "no")}
        left = Counter(
            a if a is not None else "unparseable"
            for a in answers.values()
            if a not in ("yes", "no")
        )
        subset = (
            "; kappa over the items where the orders agree (self-selected)"
            if label == "both orders agree"
            else ""
        )
        note = f"VLM 'acceptable' ({label}); {len(wanted)} labelled items judged{subset}" + (
            f"; left out: {', '.join(f'{v} {k}' for k, v in sorted(left.items()))}" if left else ""
        )
        out.append((f"vlm:{short} ({label})", decisions, note))
    return out


# =========================================================================== report


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval of a proportion k/n (NaN when n is 0)."""
    if n == 0:
        return math.nan, math.nan
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def _pct(k: int, n: int) -> str:
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else "0/0"


def _pct_ci(k: int, n: int) -> str:
    if not n:
        return "0/0"
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.0f}%, 95% CI {100 * lo:.0f}-{100 * hi:.0f}%)"


def _dist(values: Iterable[str | None], options: Sequence[str]) -> str:
    c = Counter("unparseable" if v is None else v for v in values)
    n = sum(c.values())
    keys = [*options, *(k for k in ("inconsistent", "unparseable") if k not in options)]
    return ", ".join(f"{k} {_pct(c[k], n)}" for k in keys if c[k] or k in options)


def _shown(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _gate_checks(item: LabelItem) -> tuple[bool, set[tuple[str, str | None]]]:
    if item.current is None:
        raise ValueError(f"{item.id} has no current scores")
    v = gate([scores_from_json(item.current.scores)], GateConfig()).verdicts[0]
    return v.passed, {(f.check, f.subject) for f in v.failures}


FLAT = 0.9
"""A question where at least this share of the parsed answers is "yes" is reported as
not discriminating (the answers say little about the item)."""


def _yes_shares(
    items: Sequence[LabelItem], verdicts: Mapping[str, ItemVerdict]
) -> dict[str, tuple[int, int]]:
    """Per question and order: ("yes" answers, parsed answers) over the single calls."""
    out: dict[str, tuple[int, int]] = {}
    calls = [c for it in items for c in verdicts[it.id].calls]
    for q in ("alignment", "identity", "acceptable"):
        parsed = [c.answer for c in calls if c.question == q and c.answer is not None]
        out[q] = (sum(a == "yes" for a in parsed), len(parsed))
    return out


def _graded_table(
    items: Sequence[LabelItem],
    verdicts: Mapping[str, ItemVerdict],
    *,
    gate_pass_of: Callable[[LabelItem], tuple[bool, set[tuple[str, str | None]]]],
    summary: dict[str, Any],
) -> Table:
    """The yes share per question, P(yes) from the first reply token, and (descriptive)
    how well P(yes) ranks the items the gate passes."""
    rows = []
    graded: dict[str, Any] = {}
    shares = summary["yes_share"]
    for q in ("alignment", "identity", "acceptable"):
        cs = [(it, c) for it in items for c in verdicts[it.id].calls if c.question == q]
        ps = [c.probs["yes"] for _, c in cs if c.probs is not None and "yes" in c.probs]
        masses = [c.mass for _, c in cs if c.mass is not None]
        k, n = shares[q]
        # descriptive ranking against the gate's check: the mean P(yes) of an item's calls
        per_item: dict[str, list[float]] = {}
        for it, c in cs:
            if c.probs is not None and (q != "identity" or c.character is not None):
                key = it.id if q != "identity" else f"{it.id}:{c.character}"
                per_item.setdefault(key, []).append(c.probs["yes"])
        scores, truth = [], []
        for key, vals in per_item.items():
            iid, _, name = key.partition(":")
            it = next(i for i in items if i.id == iid)
            passed, fails = gate_pass_of(it)
            if q == "acceptable":
                ok = passed
            elif q == "alignment":
                ok = ("alignment", None) not in fails
            else:
                ok = ("character", name) not in fails and ("detection", name) not in fails
            scores.append(sum(vals) / len(vals))
            truth.append(ok)
        a = auc(scores, truth) if scores else math.nan
        ps_sorted = sorted(ps)
        med = ps_sorted[len(ps_sorted) // 2] if ps_sorted else math.nan
        rows.append(
            [
                q,
                _pct(k, n) + (" NOT DISCRIMINATING" if n and k / n >= FLAT else ""),
                str(len(ps)),
                "n/a" if not ps else f"{sum(ps) / len(ps):.3f} / {med:.3f}",
                "n/a" if not masses else f"{sum(masses) / len(masses):.3f}",
                "n/a" if math.isnan(a) else f"{a:.3f} (n={len(scores)})",
            ]
        )
        graded[q] = {"p_yes_n": len(ps), "p_yes_mean": sum(ps) / len(ps) if ps else None,
                     "p_yes_median": med if ps else None,
                     "mass_mean": sum(masses) / len(masses) if masses else None,
                     "auc_vs_gate": a, "auc_n": len(scores)}  # fmt: skip
    summary["graded"] = graded
    return Table(
        "Does the judge discriminate? 'yes' share and P(yes)",
        ["question", "'yes' among parsed calls", "calls with P(yes)", "P(yes) mean / median",
         "options' share of the first token", "AUC of P(yes) vs the gate's check (descriptive)"],
        rows,
        note=(
            f"Per model call (both orders counted). A question where at least {FLAT:.0%} of "
            "the parsed answers are 'yes' is marked NOT DISCRIMINATING: its answers say "
            "little about the item, and its kappa against any rater will sit near 0. P(yes): "
            "the first reply token's probability of the 'yes' answer (alignment: 'all'), "
            "renormalised over the answer options; a graded score even where the greedy "
            "answer is always 'yes'. The AUC ranks items by their mean P(yes) against the "
            "current gate's check (pass = positive): like the agreement table below, a "
            "comparison of two machine raters, NOT a calibration."
        ),
    )  # fmt: skip


MODEL_SELECTION = (
    "Model choice (2026-11-27, cached models only, no downloads; probes on the CPU on three "
    "label-set items with obvious answers: an 'empty road' prompt whose image shows a "
    "woman on the road, a fisherman with his dog, a piggy bank): "
    "HuggingFaceTB/SmolVLM-500M-Instruct loads and takes two images (0.7-1.2 s per call on "
    "the CPU) but answered 'Yes.' to all six questions, the empty road included: no "
    "discrimination. OpenGVLab/InternVL3-1B-hf loads natively (its processor wants "
    "torchvision, which the media extra does not have, so the prompt is built in "
    "studio/scoring/vlm.py as the processor would), takes several images, 2-5 s per call on "
    "the CPU, and answered 'No' to the empty road: chosen. OpenGVLab/InternVL2-1B: the "
    "cached snapshot lacks its remote modelling code (modeling_internvl_chat.py), so it "
    "cannot load offline. AIDC-AI/Ovis2-1B: its remote code registers a config name "
    "('aimv2') transformers 5.24 already has, so it does not load. Wording (CPU probes, "
    "10 label-set items): asked 'yes, partly, or no', InternVL3 replied 'Yes, partly.' to "
    "most items (unparseable); two firmer one-word wordings made it say 'Yes' to all ten, "
    "the empty road included; asked how much of the prompt the image shows ('all, some, or "
    "none'), its replies parsed and followed the alignment score (None on the four items "
    "scored below 0.2, All on the high ones): kept, mapped to yes / partly / no. Two A/B "
    "wordings for the pairwise question (question before the images; 'first or second') "
    "picked one position in nearly every call; the order-swap check is what exposes that."
)


def vlm_judge_report(
    labelset: LabelSet,
    stored: Mapping[str, StoredVerdict],
    *,
    model: str = DEFAULT_MODEL_ID,
    verdicts_path: Path = VERDICTS_PATH,
    labels_path: Path = LABELS_PATH,
    judged_now: int = 0,
) -> EvalReport:
    items = [it for it in labelset.items if it.id in stored]
    n_set = len(labelset.items)
    verdicts = {it.id: stored[it.id].verdict for it in items}
    calls = [c for v in verdicts.values() for c in v.calls]
    seconds = sum(stored[it.id].seconds for it in items)
    tables: list[Table] = []
    summary: dict[str, Any] = {
        "items": len(items),
        "label_set_items": n_set,
        "calls": len(calls),
        "rubric": RUBRIC_HASH,
        "model": model,
    }
    # ---- what was run
    unparse = Counter(c.question for c in calls if c.answer is None)
    per_q = Counter(c.question for c in calls)
    rows = [
        ["items judged", _pct(len(items), n_set)],
        ["model calls", str(len(calls))],
        [
            "model time (sum over items)",
            f"{seconds:.0f} s ({seconds / max(len(calls), 1):.2f} s per call)",
        ],
        *[
            [f"unparseable replies: {q}", _pct(unparse[q], per_q[q])]
            for q in ("alignment", "identity", "acceptable")
        ],
    ]
    summary["unparseable"] = {
        q: [unparse[q], per_q[q]] for q in ("alignment", "identity", "acceptable")
    }
    tables.append(
        Table(
            "What was run",
            ["measure", "value"],
            rows,
            note=(
                f"Denominator: the {n_set} items of the label set "
                f"({labelset.name} v{labelset.version}); one alignment call per item, two "
                "identity calls per expected character (reference first, candidate first), "
                "two acceptable calls per item with characters (references first, candidate "
                "first; one call when no character is expected). An unparseable reply is "
                "counted here and left out of every rate below, never mapped to an answer."
            ),
        )
    )
    # ---- answer distribution
    ident = [verdicts[it.id].identity(c.name) for it in items for c in it.characters]
    rows = [
        [
            "alignment (does the image show the prompt?)",
            str(len(items)),
            _dist((verdicts[it.id].alignment for it in items), ("yes", "partly", "no")),
        ],
        [
            "identity per character (both orders combined)",
            str(len(ident)),
            _dist(ident, ("yes", "no", "absent")),
        ],
        [
            "acceptable as the keyframe (both orders combined)",
            str(len(items)),
            _dist((verdicts[it.id].acceptable for it in items), ("yes", "no")),
        ],
    ]
    summary["answers"] = {
        "alignment": dict(Counter(str(verdicts[i.id].alignment) for i in items)),
        "identity": dict(Counter(str(a) for a in ident)),
        "acceptable": dict(Counter(str(verdicts[i.id].acceptable) for i in items)),
    }
    tables.append(
        Table(
            "Answer distribution",
            ["question", "n", "answers"],
            rows,
            note=(
                "Combined: the answer when both orders gave it; 'inconsistent' when the two "
                "orders parsed and differ; 'unparseable' when either reply did not parse. "
                "No human labels are involved: this is what the VLM said, not whether it "
                "is right."
            ),
        )
    )
    # ---- does it discriminate at all
    yes_share = _yes_shares(items, verdicts)
    summary["yes_share"] = yes_share
    flat = [q for q, (k, n) in yes_share.items() if n and k / n >= FLAT]
    summary["non_discriminating"] = flat
    tables.append(_graded_table(items, verdicts, gate_pass_of=_gate_checks, summary=summary))
    # ---- order swap
    rows = []
    swap: dict[str, Any] = {}
    for question, unit in (("identity", "character"), ("acceptable", "item with characters")):
        pairs = []
        for it in items:
            v = verdicts[it.id]
            keys = [c.name for c in it.characters] if question == "identity" else [None]
            if question == "acceptable" and not it.characters:
                continue
            for k in keys:
                a = v.call(question, "reference-first", k)
                b = v.call(question, "candidate-first", k)
                if a is not None and b is not None:
                    pairs.append((a.answer, b.answer))
        both = [(a, b) for a, b in pairs if a is not None and b is not None]
        flips = sum(a != b for a, b in both)
        yes_r = sum(a == "yes" for a, _ in both)
        yes_c = sum(b == "yes" for _, b in both)
        rows.append(
            [
                f"{question} (per {unit})",
                str(len(pairs)),
                str(len(both)),
                _pct_ci(flips, len(both)),
                _pct(yes_r, len(both)),
                _pct(yes_c, len(both)),
            ]
        )
        swap[question] = {
            "pairs": len(pairs),
            "both_parsed": len(both),
            "flips": flips,
            "yes_reference_first": yes_r,
            "yes_candidate_first": yes_c,
        }
    summary["order_swap"] = swap
    tables.append(
        Table(
            "Order-swap check (reference vs candidate)",
            [
                "question",
                "ordered pairs",
                "both orders parsed",
                "flip rate",
                "'yes' with the reference first",
                "'yes' with the candidate first",
            ],
            rows,
            note=(
                "Each ordered pair is asked twice as two real model calls: reference image "
                "first, then candidate first. Flip rate: the two parsed answers differ (out "
                "of the pairs where both parsed; Wilson 95% interval, treating pairs as "
                "independent, which items of one story are not). The 'yes' rates per order "
                "show a position preference: equal rates mean the order does not move the "
                "answer on balance. The pairwise A/B check is in the pairwise report."
            ),
        )
    )
    # ---- agreement with the current gate (descriptive)
    rows = []
    agree: dict[str, Any] = {}
    gate_pass = {it.id: _gate_checks(it) for it in items}

    def add(name: str, pairs: list[tuple[bool, bool]], note: str) -> None:
        if not pairs:
            rows.append([name, "0", "n/a", "n/a", "n/a", note])
            return
        v = [p[0] for p in pairs]
        g = [p[1] for p in pairs]
        k = cohen_kappa(v, g)
        c = confusion(v, g)
        rows.append(
            [
                name,
                str(len(pairs)),
                _pct(sum(a == b for a, b in pairs), len(pairs)),
                "n/a" if math.isnan(k) else f"{k:.3f}",
                f"VLM yes & gate pass {c['tp']}, VLM yes & gate fail {c['fp']}, "
                f"VLM no & gate pass {c['fn']}, VLM no & gate fail {c['tn']}",
                note,
            ]
        )
        agree[name] = {"n": len(pairs), "kappa": k, "confusion": c}

    acc = [
        (verdicts[i].acceptable == "yes", gate_pass[i][0])
        for i in verdicts
        if verdicts[i].acceptable in ("yes", "no")
    ]
    add("acceptable vs the gate's pass", acc, "VLM answer: both orders agree")
    al = [
        (verdicts[it.id].alignment == "yes", ("alignment", None) not in gate_pass[it.id][1])
        for it in items
        if verdicts[it.id].alignment in ("yes", "partly", "no")
    ]
    add("alignment 'yes' vs the alignment check", al, "'partly' and 'no' count as not yes")
    idp = []
    for it in items:
        fails = gate_pass[it.id][1]
        for c in it.characters:
            a = verdicts[it.id].identity(c.name)
            if a in ("yes", "no", "absent"):
                ok = ("character", c.name) not in fails and ("detection", c.name) not in fails
                idp.append((a == "yes", ok))
    add(
        "identity 'yes' vs the character checks",
        idp,
        "per character, both orders agree; 'absent' counts as not yes",
    )
    summary["agreement_with_current_gate"] = agree
    tables.append(
        Table(
            "Agreement with the current gate: descriptive, NOT a calibration",
            ["comparison", "n", "agree", "kappa (VLM vs gate)", "confusion", "note"],
            rows,
            note=(
                "The gate (default thresholds on the items' current scores) is itself "
                "uncalibrated: agreement here says how alike two machine raters are, not "
                "how right either is. The label set over-samples gate failures by design "
                "(strata in the manifest's sampling), so these rates are not the pipeline's "
                "rates either. Items whose combined answer is inconsistent or unparseable "
                "are left out (n says how many remain)."
            ),
        )
    )
    # ---- calibration status
    labelled = labels_path.exists() and labels_path.stat().st_size > 0
    tables.append(
        Table(
            "Calibration against the hand labels",
            ["measure", "status"],
            [
                [
                    "Cohen's kappa, VLM 'acceptable' vs the hand labels",
                    "run `python -m evals.run judges` (the VLM rows are added there)"
                    if labelled
                    else f"waits for the hand labels: {labels_path.name} does not exist yet",
                ]
            ],
            note=(
                "Trial labels (labels-trial.jsonl, every line test: true) are not results "
                "and are not read. Until hand labels exist, this VLM judge is uncalibrated."
            ),
        )
    )
    summary["hand_labels"] = labelled
    cases = [
        {
            "item": it.id,
            "group": it.source.group,
            "stratum": it.stratum,
            "alignment": verdicts[it.id].alignment,
            "identity": {c.name: verdicts[it.id].identity(c.name) for c in it.characters},
            "acceptable": verdicts[it.id].acceptable,
            "current_gate": gate_pass[it.id][0],
            "calls": [c.as_json() for c in verdicts[it.id].calls],
        }
        for it in items
    ]
    notes = [
        *(
            [
                f"NOT DISCRIMINATING on {', '.join(flat)}: at least {FLAT:.0%} of the parsed "
                "answers are 'yes'. The greedy answers of this judge say little there; P(yes) "
                "in the 'Does the judge discriminate?' table is the graded alternative."
            ]
            if flat
            else []
        ),
        *(
            f"ORDER BIAS on {q}: 'yes' {d['yes_reference_first']}/{d['both_parsed']} with the "
            f"reference first vs {d['yes_candidate_first']}/{d['both_parsed']} with the "
            f"candidate first; {d['flips']}/{d['both_parsed']} pairs flip with the order."
            for q, d in swap.items()
            if d["both_parsed"]
            and (
                abs(d["yes_reference_first"] - d["yes_candidate_first"]) / d["both_parsed"] >= 0.1
                or d["flips"] / d["both_parsed"] >= 0.2
            )
        ),
        f"Verdicts: {_shown(verdicts_path)} ({len(items)} items for this model and rubric "
        f"{RUBRIC_HASH}; {judged_now} judged in this run, the others read from the file; "
        f"made {min(stored[i.id].at for i in items)} to {max(stored[i.id].at for i in items)}"
        f", {seconds:.0f} s of model time).",
        "The judge sees the candidate, the shot prompt, the character names and one "
        "reference picture per character; never scores, gate verdicts, strata, digests or "
        "file names (studio/scoring/vlm.py).",
        MODEL_SELECTION,
    ]
    return EvalReport(
        eval="vlm-judge",
        title=f"VLM judge on the keyframe label set: {model.split('@')[0]}",
        subject=model.split("@")[0],
        stamp={
            "date": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "label set": f"{labelset.name} v{labelset.version} ({n_set} items, "
            f"fingerprint {labelset.fingerprint()})",
            "model": model,
            "rubric": f"{RUBRIC_HASH} (studio/scoring/vlm.py RUBRIC)",
            "decoding": "greedy, at most 6 new tokens",
            "gate": GateConfig().as_json(),
            "code": source_hash(CODE),
        },
        tables=tables,
        summary=summary,
        cases=cases,
        notes=notes,
    )


def run_vlm_judge(
    *,
    run_model: bool = False,
    limit: int | None = None,
    verdicts_path: Path = VERDICTS_PATH,
    labelset_path: Path = MANIFEST_PATH,
    model: Any = None,
    progress: Callable[[str], None] | None = print,
) -> EvalReport:
    """With ``run_model``, judge the missing items first (``model``: a
    :class:`~studio.scoring.vlm.VisionLanguageModel`, default the local InternVL3); then
    the report over every stored verdict for that model and rubric."""
    labelset = _load_labelset(labelset_path)
    model_id = DEFAULT_MODEL_ID if model is None else model.model_id
    judged = 0
    if run_model:
        if model is None:
            model = InternVLModel("cuda")
        judged = judge_labelset(
            VlmJudge(model), labelset, path=verdicts_path, limit=limit, progress=progress
        )
    stored = load_verdicts(verdicts_path, labelset, model=model_id)
    if not stored:
        raise NoVerdicts(
            f"no stored VLM verdicts for {model_id} and rubric {RUBRIC_HASH} in "
            f"{verdicts_path}: run with --vlm-run (media extra, GPU)"
        )
    return vlm_judge_report(
        labelset, stored, model=model_id, verdicts_path=verdicts_path, judged_now=judged
    )
