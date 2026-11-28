"""The VLM judge eval on a synthetic label set and the fake VLM (no model, no labels)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from evals.judges import Calibration
from evals.labelset import LabelSet
from evals.report import render_markdown
from evals.vlm_judge import (
    append_verdict,
    inputs_hash,
    judge_labelset,
    load_verdicts,
    vlm_judge_report,
    vlm_raters,
    wilson,
)
from studio.scoring.vlm import RUBRIC_HASH, FakeVLM, VlmJudge, _image_key
from tests.unit.evals.labelset_fixtures import synthetic_labelset


def _preimages(n: int, groups: int, seed: int = 0) -> dict[str, bytes]:
    """digest -> bytes of the synthetic set's images (their digests are sha256 of these
    texts, so the judge's sha256 check passes)."""
    texts = [f"synthetic-candidate-{seed}-{i}" for i in range(n)]
    texts += [f"synthetic-ref-{seed}-{g}-{k}" for g in range(groups) for k in range(2)]
    return {hashlib.sha256(t.encode()).hexdigest(): t.encode() for t in texts}


BYTES = _preimages(27, 3)


def _images(ls: LabelSet, root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for d in ls.all_digests():
        (root / f"{d}.png").write_bytes(BYTES[d])
    return root


@pytest.fixture
def small(tmp_path: Path) -> tuple[LabelSet, Path, Path]:
    ls = synthetic_labelset(n=27, groups=3)
    return ls, _images(ls, tmp_path / "img"), tmp_path / "vlm-verdicts.jsonl"


def test_verdicts_are_stored_and_reused(small: tuple[LabelSet, Path, Path]) -> None:
    ls, img, path = small
    fake = FakeVLM()
    assert judge_labelset(VlmJudge(fake), ls, path=path, images=img, limit=10) == 10
    first = len(fake.calls)
    assert judge_labelset(VlmJudge(fake), ls, path=path, images=img) == 17
    assert judge_labelset(VlmJudge(fake), ls, path=path, images=img) == 0
    assert len(fake.calls) > first
    stored = load_verdicts(path, ls, model="fake-vlm")
    assert set(stored) == {it.id for it in ls.items}
    line = json.loads(path.read_text().splitlines()[0])
    assert line["rubric"] == RUBRIC_HASH
    assert line["model"] == "fake-vlm"
    assert {"raw", "answer", "order", "question"} <= set(line["calls"][0])


def test_stale_verdicts_are_not_reused(small: tuple[LabelSet, Path, Path]) -> None:
    ls, img, path = small
    judge_labelset(VlmJudge(FakeVLM()), ls, path=path, images=img, limit=3)
    assert len(load_verdicts(path, ls, model="fake-vlm")) == 3
    assert load_verdicts(path, ls, model="another-model") == {}
    assert load_verdicts(path, ls, model="fake-vlm", rubric="000000000000") == {}
    # another prompt for an item: its inputs hash changes, the old verdict is stale
    first = ls.order()[0]
    it = ls.by_id[first]
    changed = LabelSet.model_validate(
        {
            **ls.model_dump(),
            "items": [
                i.model_copy(update={"prompt": "changed"}).model_dump()
                if i.id == first
                else i.model_dump()
                for i in ls.items
            ],
        }
    )
    assert inputs_hash(it) != inputs_hash(changed.by_id[it.id])
    assert len(load_verdicts(path, changed, model="fake-vlm")) == 2


def test_report_counts_unparseable_and_flips(small: tuple[LabelSet, Path, Path]) -> None:
    ls, img, path = small
    cand_keys = {_image_key(BYTES[it.digest]) for it in ls.items}

    def answer(text: str, keys: list[str]) -> str:
        if "all, some, or none" in text:
            return "Some, all."  # every alignment reply ambiguous
        if "same character" in text:
            return "Yes" if keys[0] not in cand_keys else "No"  # follows the order
        return "Yes"

    judge_labelset(VlmJudge(FakeVLM(answer=answer)), ls, path=path, images=img)
    stored = load_verdicts(path, ls, model="fake-vlm")
    report = vlm_judge_report(ls, stored, model="fake-vlm", labels_path=path.parent / "none")
    s = report.summary
    n_chars = sum(len(it.characters) for it in ls.items)
    assert s["items"] == 27
    assert s["unparseable"]["alignment"] == [27, 27]
    assert s["unparseable"]["identity"] == [0, 2 * n_chars]
    assert s["order_swap"]["identity"] == {
        "pairs": n_chars,
        "both_parsed": n_chars,
        "flips": n_chars,
        "yes_reference_first": n_chars,
        "yes_candidate_first": 0,
    }
    assert s["order_swap"]["acceptable"]["flips"] == 0
    assert s["answers"]["alignment"] == {"None": 27}
    md = render_markdown(report)
    assert "NOT a calibration" in md
    assert "waits for the hand labels" in md
    # alignment all unparseable: its agreement row has nothing to compare
    assert s["agreement_with_current_gate"].get("alignment 'yes' vs the alignment check") is None


def test_raters_leave_out_inconsistent_and_unparseable(small: tuple[LabelSet, Path, Path]) -> None:
    ls, img, path = small
    cand_keys = {_image_key(BYTES[it.digest]) for it in ls.items}

    def answer(text: str, keys: list[str]) -> str:
        if "Would you use" in text:
            return "No" if keys[0] in cand_keys else "Yes"  # follows the order
        return "Yes"

    judge_labelset(VlmJudge(FakeVLM(answer=answer)), ls, path=path, images=img)
    raters = {
        name: (dec, note)
        for name, dec, note in vlm_raters(ls.items, path=path, labelset=ls, model="fake-vlm")
    }
    assert set(raters) == {
        "vlm:fake-vlm (both orders agree)",
        "vlm:fake-vlm (inconsistent orders count as no)",
        "vlm:fake-vlm (references first)",
        "vlm:fake-vlm (candidate first)",
    }
    no_chars = [it.id for it in ls.items if not it.characters]
    both, note = raters["vlm:fake-vlm (both orders agree)"]
    assert set(both) == set(no_chars)  # single-call items only; the rest inconsistent
    assert "inconsistent" in note
    assert "self-selected" in note
    full = raters["vlm:fake-vlm (inconsistent orders count as no)"][0]
    assert len(full) == 27
    assert not any(full.values())
    # a single call (no character) shows the candidate first: "No" in every variant
    refs_first = raters["vlm:fake-vlm (references first)"][0]
    assert all(refs_first[i] != (i in no_chars) for i in refs_first)
    assert not any(raters["vlm:fake-vlm (candidate first)"][0].values())
    # plugs into the calibration (synthetic human labels, tests only)
    cal = Calibration(
        human={it.id: True for it in ls.items}, groups={it.id: it.source.group for it in ls.items}
    )
    for name, (dec, note) in raters.items():
        cal.add_rater(name, dec, note)
    assert [r["n"] for r in cal.rows()] == [len(no_chars), 27, 27, 27]
    assert vlm_raters(ls.items, path=path.parent / "absent.jsonl", labelset=ls) == []


def test_append_is_one_line_per_verdict(small: tuple[LabelSet, Path, Path]) -> None:
    ls, img, path = small
    judge_labelset(VlmJudge(FakeVLM()), ls, path=path, images=img, limit=2)
    v = next(iter(load_verdicts(path, ls, model="fake-vlm").values()))
    append_verdict(path, v)  # a rerun appends; the latest line counts
    assert len(path.read_text().splitlines()) == 3
    assert len(load_verdicts(path, ls, model="fake-vlm")) == 2


def test_wilson_interval() -> None:
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3)
    assert hi == pytest.approx(0.7634, abs=1e-3)
    assert wilson(0, 0)[0] != wilson(0, 0)[0]  # NaN


def test_judges_report_gets_the_vlm_rows(tmp_path: Path) -> None:
    """The calibration path: SYNTHETIC hand labels (tests only) and fake VLM verdicts in
    tmp files; the judges report adds the four VLM raters with their denominators."""
    from evals.judges import run_judges
    from tests.unit.evals.labelset_fixtures import planted_labels, write

    ls = synthetic_labelset()
    manifest, labels = write(ls, planted_labels(ls), tmp_path)
    data = _preimages(180, 15)
    img = tmp_path / "img"
    img.mkdir()
    for d in ls.all_digests():
        (img / f"{d}.png").write_bytes(data[d])
    cand_keys = {_image_key(data[it.digest]) for it in ls.items}

    def answer(text: str, keys: list[str]) -> str:
        if "Would you use" in text:  # inconsistent on every item with a character
            return "No" if keys[0] in cand_keys else "Yes"
        return "All" if "all, some, or none" in text else "Yes"

    path = tmp_path / "vlm.jsonl"
    judge_labelset(VlmJudge(FakeVLM(answer=answer)), ls, path=path, images=img)
    s = run_judges(
        null_reps=0, labelset_path=manifest, labels_path=labels, vlm_verdicts=path,
        vlm_model="fake-vlm",
    ).summary  # fmt: skip
    rows = {r["rater"]: r for r in s["calibration"] if r["rater"].startswith("vlm:")}
    no_chars = sum(not it.characters for it in ls.items)
    assert {k: v["n"] for k, v in rows.items()} == {
        "vlm:fake-vlm (both orders agree)": no_chars,
        "vlm:fake-vlm (inconsistent orders count as no)": 180,
        "vlm:fake-vlm (references first)": 180,
        "vlm:fake-vlm (candidate first)": 180,
    }
    # the default verdict file has no verdict for synthetic items: no VLM rows
    s0 = run_judges(null_reps=0, labelset_path=manifest, labels_path=labels).summary
    assert not [r for r in s0["calibration"] if r["rater"].startswith("vlm:")]


def test_a_judge_that_always_says_yes_is_flagged(small: tuple[LabelSet, Path, Path]) -> None:
    from studio.scoring.vlm import Reply

    ls, img, path = small

    def answer(text: str, keys: list[str]) -> Reply:
        if "all, some, or none" in text:
            return Reply("All", {"all": 0.5, "some": 0.3, "none": 0.2}, 0.9)
        if "yes, no, or absent" in text:
            return Reply("Yes", {"yes": 0.8, "no": 0.1, "absent": 0.1}, 0.9)
        return Reply("Yes", {"yes": 0.75, "no": 0.25}, 0.9)

    judge_labelset(VlmJudge(FakeVLM(answer=answer)), ls, path=path, images=img)
    report = vlm_judge_report(
        ls, load_verdicts(path, ls, model="fake-vlm"), model="fake-vlm",
        labels_path=path.parent / "none",
    )  # fmt: skip
    s = report.summary
    assert s["non_discriminating"] == ["alignment", "identity", "acceptable"]
    assert s["graded"]["acceptable"]["p_yes_mean"] == pytest.approx(0.75)
    assert s["graded"]["alignment"]["p_yes_mean"] == pytest.approx(0.5)
    md = render_markdown(report)
    assert "NOT DISCRIMINATING" in md
