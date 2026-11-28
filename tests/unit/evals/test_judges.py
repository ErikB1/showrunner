"""The judge analysis (``evals/judges.py``) on SYNTHETIC labels with a known answer, the
metric functions, the grouped split, the exported judge and the gate option.

No label here is a human's: they come from a planted rule or are shuffled
(``tests/unit/evals/labelset_fixtures.py``)."""

from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from pathlib import Path

import pytest

from evals import judges
from evals.judges import (
    Calibration,
    LabelsUnusable,
    NotEnoughLabels,
    auc,
    best_threshold,
    cluster_bootstrap,
    cohen_kappa,
    confusion,
    cross_validate,
    export_judge,
    fit_model,
    grouped_folds,
    item_features,
    run_judges,
)
from evals.labels import append_label
from evals.report import render_markdown, write_report
from studio.scoring import CandidateScores, CharacterScore, GateConfig, JudgeModel, gate
from studio.scoring.judge import FEATURES, load_judge
from studio.stages.keyframes import gate_config
from tests.unit.evals.labelset_fixtures import (
    planted_labels,
    planted_score,
    synthetic_labelset,
    write,
)

# =========================================================================== metrics


def test_auc_known_values() -> None:
    assert auc([0.1, 0.2, 0.8, 0.9], [False, False, True, True]) == 1.0
    assert auc([0.9, 0.8, 0.2, 0.1], [False, False, True, True]) == 0.0
    assert auc([0.5, 0.5, 0.5, 0.5], [False, True, False, True]) == 0.5
    # 1 positive at 0.6 vs negatives 0.4 (win), 0.6 (tie), 0.7 (loss): (1 + 0.5) / 3
    assert auc([0.6, 0.4, 0.6, 0.7], [True, False, False, False]) == pytest.approx(0.5)
    assert math.isnan(auc([0.1, 0.2], [True, True]))


def test_cohen_kappa_known_values() -> None:
    a = [True, True, False, False]
    assert cohen_kappa(a, a) == 1.0
    assert cohen_kappa(a, [not x for x in a]) == -1.0
    # textbook 2x2: 20 yes-yes, 5 yes-no, 10 no-yes, 15 no-no -> po 0.7, pe 0.5, kappa 0.4
    x = [True] * 25 + [False] * 25
    y = [True] * 20 + [False] * 5 + [True] * 10 + [False] * 15
    assert cohen_kappa(x, y) == pytest.approx(0.4)
    assert math.isnan(cohen_kappa([True, True], [True, True]))


def test_confusion_and_best_threshold() -> None:
    assert confusion([True, True, False, False], [True, False, True, False]) == {
        "tp": 1, "fp": 1, "fn": 1, "tn": 1,
    }  # fmt: skip
    cut, acc = best_threshold([0.1, 0.3, 0.6, 0.9], [False, False, True, True])
    assert 0.3 < cut < 0.6
    assert acc == 1.0


def test_cluster_bootstrap_is_deterministic_and_brackets_the_estimate() -> None:
    rng = random.Random(3)
    s = [rng.random() for _ in range(120)]
    y = [v + rng.gauss(0, 0.3) > 0.5 for v in s]
    groups = [f"g{i % 12}" for i in range(120)]

    def stat(ix: Sequence[int]) -> float:
        return auc([s[i] for i in ix], [y[i] for i in ix])

    one = cluster_bootstrap(stat, groups, reps=300, seed=1)
    assert one == cluster_bootstrap(stat, groups, reps=300, seed=1)
    lo, hi, valid = one
    assert valid == 300
    assert lo < auc(s, y) < hi


def test_grouped_folds_never_split_a_group() -> None:
    groups = [f"g{i % 13}" for i in range(181)] + ["solo"]
    folds = grouped_folds(groups, 5)
    assert len(folds) == 5
    assert sorted(i for f in folds for i in f) == list(range(len(groups)))
    for f in folds:
        others = {groups[i] for g in folds if g is not f for i in g}
        assert not ({groups[i] for i in f} & others)
    sizes = [len(f) for f in folds]
    assert max(sizes) - min(sizes) <= 15  # roughly balanced (one group is ~14 items)
    assert grouped_folds(groups, 5) == folds  # deterministic
    assert len(grouped_folds(["a", "a", "b"], 5)) == 2
    with pytest.raises(ValueError, match="two groups"):
        grouped_folds(["a", "a"], 5)


def test_cross_validation_keeps_groups_out_of_their_own_training() -> None:
    """A feature that identifies the group and a label that is a property of the group:
    out of fold the model cannot have seen the group, so it is at chance (an ungrouped
    split would score it almost perfectly)."""
    rng = random.Random(0)
    groups = [f"g{i % 20}" for i in range(200)]
    group_label = {f"g{k}": rng.random() < 0.5 for k in range(20)}
    y = [group_label[g] for g in groups]
    x = [[float(int(g[1:])), rng.random()] for g in groups]
    res = cross_validate("gbm", x, y, groups, features=("aesthetic", "style_ratio"))
    for f in set(res.fold):
        test = {groups[i] for i in range(200) if res.fold[i] == f}
        train = {groups[i] for i in range(200) if res.fold[i] != f}
        assert not test & train
    assert auc(res.probability, y) < 0.75


# =========================================================================== the analysis


def test_planted_signal_is_recovered(tmp_path: Path) -> None:
    labelset = synthetic_labelset()
    planted = planted_labels(labelset)
    manifest, labels = write(labelset, planted, tmp_path)
    report = run_judges(
        null_reps=0, labelset_path=manifest, labels_path=labels, save_judge=tmp_path / "j.json"
    )
    s = report.summary
    assert s["items"] == 180
    # the best any model can do here: the planted score itself
    oracle = auc(
        [planted_score(it) for it in labelset.items], [lab.acceptable == "yes" for lab in planted]
    )
    assert oracle > 0.85
    for kind in ("logistic", "gbm"):
        assert s[f"auc:{kind}:gate"] > 0.8, s[f"auc:{kind}:gate"]
        assert s[f"auc:{kind}:gate"] > oracle - 0.08
        lo, hi = s[f"auc_ci:{kind}:gate"]
        assert lo < s[f"auc:{kind}:gate"] < hi
    # the learned judge beats either planted metric alone
    single = {m["metric"]: m["auc"] for m in s["single_metrics"]}
    assert s["auc:logistic:gate"] > single["alignment_logit"]
    assert s["auc:logistic:gate"] > single["identity_min"]
    learned = next(
        r for r in s["calibration"] if r["rater"].startswith("learned judge: logistic on gate")
    )
    assert learned["kappa"] > 0.4
    md = render_markdown(report)
    for heading in ("Learned judge: grouped cross-validation", "Single metrics",
                    "Calibration: Cohen's kappa", "Question 1", "Question 2",
                    "What would change in the gate", "IN-SAMPLE"):  # fmt: skip
        assert heading in md
    md_path, js_path = write_report(report, tmp_path / "reports")
    assert md_path.name.startswith("judges-synthetic-labels-v1-")
    assert json.loads(js_path.read_text())["summary"]["items"] == 180
    # the saved judge loads and scores like the analysis' logistic model on all items
    judge = load_judge(tmp_path / "j.json")
    assert judge.kind == "logistic"
    assert judge.features == FEATURES
    assert judge.trained["n"] == 180


def test_shuffled_labels_are_at_chance(tmp_path: Path) -> None:
    labelset = synthetic_labelset()
    manifest, labels = write(labelset, planted_labels(labelset, shuffle=True), tmp_path)
    s = run_judges(null_reps=30, labelset_path=manifest, labels_path=labels).summary
    for kind in ("logistic", "gbm"):
        assert 0.35 < s[f"auc:{kind}:gate"] < 0.65, s[f"auc:{kind}:gate"]
        lo, hi = s[f"auc_null:{kind}:gate"]  # the chance range from refits on permutations
        assert 0.25 < lo < 0.5 < hi < 0.75, (lo, hi)
    for row in s["calibration"]:
        assert abs(row["kappa"]) < 0.25 or math.isnan(row["kappa"]), row


def test_no_hand_labels_means_no_report(tmp_path: Path) -> None:
    labelset = synthetic_labelset()
    manifest, _ = write(labelset, [], tmp_path)
    with pytest.raises(NotEnoughLabels, match="no hand labels yet"):
        run_judges(null_reps=0, labelset_path=manifest, labels_path=tmp_path / "absent.jsonl")
    few = tmp_path / "few"
    few.mkdir()
    manifest, labels = write(labelset, planted_labels(labelset)[:20], few)
    with pytest.raises(NotEnoughLabels, match="needs at least"):
        run_judges(null_reps=0, labelset_path=manifest, labels_path=labels)


def test_a_test_label_in_the_hand_label_file_is_refused(tmp_path: Path) -> None:
    labelset = synthetic_labelset()
    labels = planted_labels(labelset)
    manifest, path = write(labelset, labels, tmp_path)
    append_label(path, labels[0].model_copy(update={"test": True}))
    with pytest.raises(LabelsUnusable, match="test label"):
        run_judges(null_reps=0, labelset_path=manifest, labels_path=path)


def test_the_latest_label_counts_in_the_analysis(tmp_path: Path) -> None:
    labelset = synthetic_labelset()
    labels = planted_labels(labelset)
    manifest, path = write(labelset, labels, tmp_path)
    before = run_judges(null_reps=0, labelset_path=manifest, labels_path=path).summary["acceptable"]
    flip = labels[0].model_copy(
        update={"acceptable": "no" if labels[0].acceptable == "yes" else "yes"}
    )
    append_label(path, flip)
    after = run_judges(null_reps=0, labelset_path=manifest, labels_path=path).summary["acceptable"]
    assert after == before + (1 if flip.acceptable == "yes" else -1)


def test_another_rater_is_one_call() -> None:
    human = {"a": True, "b": False, "c": True, "d": False}
    cal = Calibration(human=human, groups={"a": "g1", "b": "g1", "c": "g2", "d": "g2"})
    cal.add_rater("vlm:some-model", {"a": True, "b": False, "c": False})
    (row,) = cal.rows()
    assert (row["rater"], row["n"], row["agree"]) == ("vlm:some-model", 3, 2)
    with pytest.raises(ValueError, match="without a human label"):
        cal.add_rater("x", {"zz": True})


# =========================================================================== the exported judge


def _xy(n: int = 160) -> tuple[list[list[float]], list[bool]]:
    labelset = synthetic_labelset(n=n)
    labels = {lab.item: lab.acceptable == "yes" for lab in planted_labels(labelset)}
    x = [[item_features(it)[k] for k in FEATURES] for it in labelset.items]
    return x, [labels[it.id] for it in labelset.items]


@pytest.mark.parametrize("kind", ["logistic", "gbm"])
def test_exported_judge_matches_scikit_learn(kind: str, tmp_path: Path) -> None:
    x, y = _xy()
    model = fit_model(kind, x, y)
    judge = export_judge(model, kind, FEATURES, 0.5, x, {"n": len(y)})
    judge.save(tmp_path / "judge.json")
    loaded = load_judge(tmp_path / "judge.json")
    expected = model.predict_proba(x)[:, 1]
    for row, p in zip(x, expected, strict=True):
        assert loaded.probability_of(row) == pytest.approx(float(p), abs=1e-9)


def _cand(alignment: float, ratio: float) -> CandidateScores:
    return CandidateScores(
        artifact="a" * 64,
        prompt="p",
        alignment=alignment,
        aesthetic=6.0,
        characters=(CharacterScore("Pip", ratio * 0.9, ratio, 0.9, True, "fox", None),),
    )


def _toy_judge(threshold: float = 0.5) -> JudgeModel:
    # P(acceptable) rises with alignment only
    return JudgeModel(
        kind="logistic",
        features=FEATURES,
        threshold=threshold,
        intercept=0.0,
        coef=(1.0, 0, 0, 0, 0, 0, 0),
        mean=(0.0,) * 7,
        scale=(1.0,) * 7,
    )


def test_gate_without_a_judge_is_unchanged() -> None:
    cfg = GateConfig()
    assert cfg.judge is None
    assert "judge" not in cfg.as_json()
    assert gate_config(cfg.as_json()) == cfg


def test_gate_with_a_judge_decides_by_the_judge() -> None:
    cfg = GateConfig(judge=_toy_judge())
    low_align_good_identity = _cand(0.02, 0.95)  # the thresholds fail it (alignment < 0.1)
    assert not gate([low_align_good_identity]).verdicts[0].passed
    v = gate([low_align_good_identity], cfg).verdicts[0]
    assert not v.passed  # logit(0.02) < 0: the toy judge fails it too
    assert [f.check for f in v.failures] == ["judge", "alignment"]
    rescued = _cand(0.7, 0.5)  # identity fails the threshold, the judge passes it
    assert not gate([rescued]).verdicts[0].passed
    assert gate([rescued], cfg).verdicts[0].passed
    # the gate JSON carries the judge, and the stage rebuilds the same decisions
    again = gate_config(json.loads(json.dumps(cfg.as_json())))
    assert again.judge == cfg.judge
    assert gate([rescued], again).verdicts[0].passed


def test_judge_rejects_bad_files() -> None:
    with pytest.raises(ValueError, match="not a keyframe judge"):
        JudgeModel.from_json({"format": "other"})
    with pytest.raises(ValueError, match="unknown judge features"):
        JudgeModel(
            kind="logistic", features=("nope",), threshold=0.5, coef=(1,), mean=(0,), scale=(1,)
        )
    assert judges.MIN_LABELS > 0


# =========================================================================== the command


def test_the_command_says_so_and_writes_nothing_before_labels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from evals.run import main

    code = main(["judges", "--labels", str(tmp_path / "none.jsonl"), "--out", str(tmp_path)])
    assert code == 1
    assert "no hand labels yet" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_unusable_labels_give_a_message_not_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from evals.run import main

    labelset = synthetic_labelset()
    labels = planted_labels(labelset)
    labels += [lab.model_copy(update={"labeller": "someone-else"}) for lab in labels[:3]]
    manifest, path = write(labelset, labels, tmp_path)
    with pytest.raises(LabelsUnusable, match="several labellers"):
        run_judges(null_reps=0, labelset_path=manifest, labels_path=path)
    # through the command (on the committed set, so these labels do not fit it either)
    code = main(["judges", "--labels", str(path), "--out", str(tmp_path / "out")])
    assert code == 1
    assert "judges: " in capsys.readouterr().err
    code = main(["judges", "--labels", str(path), "--labeller", "synthetic",
                 "--out", str(tmp_path / "out")])  # fmt: skip
    assert code == 1
    assert "another version of the label set" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
