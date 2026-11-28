"""The label file (``evals/labels.py``): append-only, the latest answer per (labeller,
item) counts, hand and test labels kept apart; and the label set (``evals/labelset.py``,
``evals/labelset_build.py``): the committed manifest, the image check, the order, the
stratified draw."""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from evals.labels import (
    Label,
    LabelFileError,
    append_label,
    check_against,
    history,
    latest,
    load_hand_labels,
    load_labels,
    validate_for,
)
from evals.labelset import MANIFEST_PATH, check_images, item_id, load_labelset
from evals.labelset_build import (
    classify_kind,
    classify_scale,
    current_outcome,
    draw,
)
from tests.unit.evals.labelset_fixtures import synthetic_labelset


def _label(item: str, labeller: str = "author", **kw: Any) -> Label:
    base: dict[str, Any] = {
        "item": item,
        "labeller": labeller,
        "at": "2026-11-28T09:00:00Z",
        "alignment": "yes",
        "identity": {"Pip": "yes"},
        "acceptable": "yes",
        "labelset": "v1:abc",
    }
    return Label(**(base | kw))


def test_a_relabel_appends_and_the_latest_counts(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    append_label(path, _label("kf-0000000001", acceptable="yes"))
    append_label(path, _label("kf-0000000002"))
    append_label(path, _label("kf-0000000001", acceptable="no", at="2026-11-28T09:05:00Z"))
    lines = path.read_text().splitlines()
    assert len(lines) == 3  # nothing rewritten
    labels = load_labels(path)
    counting = latest(labels)
    assert counting["kf-0000000001"].acceptable == "no"
    assert len(counting) == 2
    assert [h.acceptable for h in history(labels, "kf-0000000001", "author")] == ["yes", "no"]


def test_labellers_are_kept_apart(tmp_path: Path) -> None:
    labels = [_label("kf-0000000001"), _label("kf-0000000001", labeller="erik", acceptable="no")]
    with pytest.raises(ValueError, match="several labellers"):
        latest(labels)
    assert latest(labels, "author")["kf-0000000001"].acceptable == "yes"
    assert latest(labels, "erik")["kf-0000000001"].acceptable == "no"


def test_hand_label_file_refuses_test_labels_and_bad_lines(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    append_label(path, _label("kf-0000000001"))
    assert len(load_hand_labels(path)) == 1
    append_label(path, _label("kf-0000000002", test=True))
    with pytest.raises(LabelFileError, match="test label"):
        load_hand_labels(path)
    assert len(load_labels(path)) == 2  # a test file reads fine
    bad = tmp_path / "bad.jsonl"
    bad.write_text(_label("kf-0000000001").model_dump_json() + "\n{not json\n")
    with pytest.raises(LabelFileError, match=r"bad.jsonl:2"):
        load_labels(bad)
    assert load_labels(tmp_path / "absent.jsonl") == []


def test_labels_must_fit_their_item() -> None:
    labelset = synthetic_labelset(n=20)
    with_pip = next(it for it in labelset.items if it.characters)
    without = next(it for it in labelset.items if not it.characters)
    validate_for(_label(with_pip.id), with_pip)
    with pytest.raises(ValueError, match="do not match"):
        validate_for(_label(without.id), without)
    with pytest.raises(ValueError, match="do not match"):
        validate_for(_label(with_pip.id, identity={}), with_pip)
    problems = check_against({"kf-ffffffffff": _label("kf-ffffffffff")}, labelset)
    assert problems == ["kf-ffffffffff: not an item of the label set"]
    with pytest.raises(ValueError, match="item"):
        _label("kf-1", labeller="author")  # not an item id
    with pytest.raises(ValueError, match="alignment"):
        _label("kf-0000000001", alignment="maybe")


# =========================================================================== the label set


def test_the_committed_label_set() -> None:
    labelset = load_labelset(MANIFEST_PATH)
    n = len(labelset.items)
    assert 150 <= n <= 200
    for it in labelset.items:
        assert it.id == item_id(it.digest)
        assert it.current is not None
        assert {c["name"] for c in it.current.scores["characters"]} == {
            c.name for c in it.characters
        }
        for ch in it.characters:
            assert len(ch.references) >= 2
    order = labelset.order()
    assert sorted(order) == sorted(it.id for it in labelset.items)
    assert order == labelset.order()  # fixed
    # the order does not follow the strata: the first 30 come from several of them
    first = Counter(labelset.by_id[i].stratum for i in order[:30])
    assert len(first) >= 3
    # both eras, passes and failures of each check, humans and animals, close and wide
    strata = Counter(it.stratum for it in labelset.items)
    for name in ("siglip2/pass", "siglip2/fail-alignment", "siglip2/fail-identity",
                 "dinov2/pass", "dinov2/fail-alignment", "dinov2/fail-identity"):  # fmt: skip
        assert strata[name] >= 5, (name, strata)
    kinds = Counter(c.kind for it in labelset.items for c in it.characters)
    assert min(kinds["human"], kinds["animal"]) >= 30, kinds
    scales = Counter(it.scale for it in labelset.items)
    assert min(scales["close"], scales["wide"]) >= 25, scales


def test_check_images_reports_missing_and_corrupt(tmp_path: Path) -> None:
    labelset = synthetic_labelset(n=3)
    digests = labelset.all_digests()
    result = check_images(labelset, tmp_path)
    assert result == {"missing": digests, "corrupt": []}
    (tmp_path / f"{digests[0]}.png").write_bytes(b"not the image")
    assert check_images(labelset, tmp_path)["corrupt"] == [digests[0]]


def test_classifiers() -> None:
    assert classify_kind("Penny", "yellow piggy bank", "a cartoon piggy bank") == "other"
    assert classify_kind("fisherman", "old man", "an old man with his sandy dog") == "human"
    assert classify_kind("Ana", "Late 20s", "Late 20s, petite") == "human"
    assert classify_kind("Pip", "A small", "a small fluffy red fox") == "animal"
    assert classify_scale("close-up, slow push-in", "Pip walks") == "close"
    assert classify_scale(None, "A wide shot of the harbour") == "wide"
    assert classify_scale(None, "Pip walks") == "medium"
    assert current_outcome(["alignment", "character"]) == "fail-both"
    assert current_outcome(["detection"]) == "fail-identity"
    assert current_outcome(["style"]) == "fail-style"
    assert current_outcome([]) == "pass"


def _pool(n: int, outcome: str, era: str = "siglip2", groups: int = 4) -> list[dict[str, Any]]:
    return [
        {
            "digest": hashlib.sha256(f"{outcome}{era}{i}".encode()).hexdigest(),
            "outcome": outcome,
            "stored": {"era": era},
            "source": {"group": f"g{i % groups}", "shot": f"s{i % 5}", "attempt": 1},
            "characters": [{"kind": "human" if i % 2 else "animal"}],
            "scale": ["close", "wide"][i % 2],
        }
        for i in range(n)
    ]


def test_draw_fills_quotas_moves_the_shortfall_to_pass_and_caps_groups() -> None:
    pool = _pool(50, "pass") + _pool(10, "fail-alignment") + _pool(3, "fail-identity")
    quotas = {"siglip2": {"pass": 10, "fail-alignment": 8, "fail-identity": 6}}
    chosen, counts = draw(pool, quotas, seed=1, group_cap=100)
    assert counts["siglip2/fail-alignment"] == {"pool": 10, "wanted": 8, "chosen": 8}
    assert counts["siglip2/fail-identity"] == {"pool": 3, "wanted": 3, "chosen": 3}
    assert counts["siglip2/pass"]["wanted"] == 13  # 10 + the 3 identity failures missing
    assert len({p["digest"] for p in chosen}) == len(chosen) == 24
    assert draw(pool, quotas, seed=1, group_cap=100)[0] == chosen  # seeded
    # spread over groups and kinds inside a stratum
    passes = [p for p in chosen if p["stratum"] == "siglip2/pass"]
    assert len({p["source"]["group"] for p in passes}) == 4
    assert {p["characters"][0]["kind"] for p in passes} == {"human", "animal"}
    capped, _ = draw(pool, quotas, seed=1, group_cap=3)
    assert max(Counter(p["source"]["group"] for p in capped).values()) <= 3
