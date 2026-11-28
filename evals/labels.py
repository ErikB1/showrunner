"""Human labels on the keyframe label set (:mod:`evals.labelset`): an append-only JSONL file.

One line per answer the labeller saved (``serve/labelling.py``'s page writes them)::

    {"item": "kf-1a2b3c4d5e", "labeller": "author", "at": "2026-11-28T09:12:03Z",
     "alignment": "partly", "identity": {"Pip": "yes"}, "acceptable": "yes",
     "seconds": 7.4, "test": false, "labelset": "v1:3f9c2a7b10de"}

Questions: ``alignment`` (does the image show what the prompt describes: yes / partly /
no), ``identity`` per expected character (the same character as the references: yes /
no / absent = not in the frame), ``acceptable`` (acceptable as the shot's keyframe:
yes / no).

The history rule
----------------
Nothing is ever rewritten: a re-label appends a new line, and **the latest line per
(labeller, item) counts** (:func:`latest`). The file keeps every earlier answer.

Hand labels and test labels
---------------------------
``labels.jsonl`` holds the hand labels only: a line with ``"test": true`` in it is an
error (:func:`load_hand_labels`). Labels made to try the page (by a Claude agent)
go to another file, every line marked ``"test": true``, and are never read by the
analysis as human labels.
"""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evals.labelset import LABELSET_DIR, LabelItem, LabelSet

__all__ = [
    "LABELS_PATH",
    "TRIAL_LABELS_PATH",
    "Label",
    "LabelFileError",
    "append_label",
    "latest",
    "load_hand_labels",
    "load_labels",
    "now_iso",
    "validate_for",
]

LABELS_PATH = LABELSET_DIR / "labels.jsonl"
TRIAL_LABELS_PATH = LABELSET_DIR / "labels-trial.jsonl"

Alignment = Literal["yes", "partly", "no"]
Identity = Literal["yes", "no", "absent"]
Acceptable = Literal["yes", "no"]


class LabelFileError(ValueError):
    """A label file line that is not a valid label (with its path and line number)."""


class Label(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    item: str = Field(pattern=r"^kf-[0-9a-f]{10}$")
    labeller: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.@-]+$")
    at: str
    """When it was saved (ISO 8601, UTC)."""
    alignment: Alignment
    identity: dict[str, Identity] = {}
    acceptable: Acceptable
    seconds: float | None = Field(default=None, ge=0)
    """Time from showing the item to saving the answer (the page's clock)."""
    test: bool = False
    """A label made to try the tool, not a human judgement for the analysis."""
    labelset: str
    """``v<version>:<fingerprint>`` of the set the label was made on."""


def now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def validate_for(label: Label, item: LabelItem) -> None:
    """``ValueError`` unless the label answers every expected character of ``item`` and no
    other."""
    expected = {c.name for c in item.characters}
    if set(label.identity) != expected:
        raise ValueError(
            f"identity answers {sorted(label.identity)} do not match the item's characters "
            f"{sorted(expected)}"
        )


def append_label(path: Path, label: Label) -> None:
    """Append one line (under an exclusive lock, flushed to disk)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = label.model_dump_json() + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def load_labels(path: Path) -> list[Label]:
    """Every line of a label file, in file order (an absent file: no labels)."""
    if not path.exists():
        return []
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(Label.model_validate(json.loads(line)))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise LabelFileError(f"{path}:{n}: not a label: {exc}") from exc
    return out


def load_hand_labels(path: Path) -> list[Label]:
    """:func:`load_labels`, refusing a test label in the hand-label file."""
    labels = load_labels(path)
    tests = [i for i, lab in enumerate(labels) if lab.test]
    if tests:
        raise LabelFileError(
            f"{path}: {len(tests)} test label(s) in the hand-label file (first: line "
            f"{tests[0] + 1}); test labels belong in another file"
        )
    return labels


def latest(labels: Iterable[Label], labeller: str | None = None) -> dict[str, Label]:
    """The counting label per item: the last line for it (of ``labeller`` if given; with
    several labellers and none given, ``ValueError``)."""
    chosen = [lab for lab in labels if labeller is None or lab.labeller == labeller]
    names = {lab.labeller for lab in chosen}
    if labeller is None and len(names) > 1:
        raise ValueError(f"labels from several labellers {sorted(names)}: name one")
    out: dict[str, Label] = {}
    for lab in chosen:
        out[lab.item] = lab  # later lines replace earlier ones
    return out


def check_against(labels: Mapping[str, Label], labelset: LabelSet) -> list[str]:
    """Problems of counting labels against the set (unknown items, wrong characters)."""
    problems = []
    for item, lab in labels.items():
        it = labelset.by_id.get(item)
        if it is None:
            problems.append(f"{item}: not an item of the label set")
            continue
        try:
            validate_for(lab, it)
        except ValueError as exc:
            problems.append(f"{item}: {exc}")
    return problems


def history(labels: Sequence[Label], item: str, labeller: str) -> list[Label]:
    """Every answer of ``labeller`` on ``item``, oldest first."""
    return [lab for lab in labels if lab.item == item and lab.labeller == labeller]
