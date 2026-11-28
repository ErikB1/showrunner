"""The VLM judge's prompts, parsing and order swaps, on the deterministic fake."""

from __future__ import annotations

import subprocess
import sys

import pytest

from studio.scoring.vlm import (
    RUBRIC_HASH,
    Call,
    CharacterRef,
    FakeVLM,
    InternVLModel,
    PairVerdict,
    VisionLanguageModel,
    VlmJudge,
    combine,
    parse_answer,
)

CAND, REF_PIP, REF_OWL = b"candidate-image", b"pip-reference", b"owl-reference"


@pytest.mark.parametrize(
    ("text", "options", "expected"),
    [
        ("Yes.", ("yes", "partly", "no"), "yes"),
        ("partly", ("yes", "partly", "no"), "partly"),
        ("No, the road is not empty", ("yes", "partly", "no"), "no"),
        ("Yes, partly.", ("yes", "partly", "no"), None),  # names two options: ambiguous
        ("Maybe", ("yes", "partly", "no"), None),
        ("", ("yes", "no"), None),
        ("The answer is yes", ("yes", "no"), None),  # first word must be the answer
        ("Absent.", ("yes", "no", "absent"), "absent"),
        ("Yes, Mara in image 2 is", ("yes", "no", "absent"), "yes"),
        ("A", ("a", "b"), "a"),
        ("Image B.", ("a", "b"), "b"),
        ("B is a better keyframe", ("a", "b"), "b"),  # letters: the article 'a' is no option
        ("Both", ("a", "b"), None),
    ],
)
def test_parse_is_strict(text: str, options: tuple[str, ...], expected: str | None) -> None:
    assert parse_answer(text, options) == expected


@pytest.mark.parametrize(
    ("reply", "answer"),
    [
        ("All of it.", "yes"),
        ("Some", "partly"),
        ("None.", "no"),
        ("Yes", None),
        ("All, some.", None),
    ],
)
def test_alignment_reply_maps_to_the_labelling_answer(reply: str, answer: str | None) -> None:
    fake = FakeVLM(answer=lambda text, keys: reply)
    v = VlmJudge(fake).judge_item("p", CAND, [])
    assert v.alignment == answer
    assert v.call("alignment", "single").raw == reply  # type: ignore[union-attr]


def test_combine_needs_both_orders() -> None:
    assert combine("yes", "yes") == "yes"
    assert combine("yes", "no") == "inconsistent"
    assert combine("yes", None) is None
    assert combine(None, None) is None


def test_item_calls_both_orders_and_sees_no_identifiers() -> None:
    fake = FakeVLM(answer=lambda text, keys: "All." if "all, some, or none" in text else "Yes.")
    v = VlmJudge(fake).judge_item(
        "A fox in the snow", CAND, [CharacterRef("Pip", REF_PIP), CharacterRef("Owl", REF_OWL)]
    )
    # 1 alignment + 2 x 2 identity + 2 acceptable
    assert len(fake.calls) == 7
    orders = [(c.question, c.order, c.character) for c in v.calls]
    assert ("identity", "reference-first", "Pip") in orders
    assert ("identity", "candidate-first", "Owl") in orders
    assert ("acceptable", "reference-first", None) in orders
    assert ("acceptable", "candidate-first", None) in orders
    # image order really swaps: reference first, then candidate first
    from studio.scoring.vlm import _image_key

    ident = [c for c in fake.calls if "same character" in c[0] and "Pip" in c[0]]
    assert ident[0][1] == [_image_key(REF_PIP), _image_key(CAND)]
    assert ident[1][1] == [_image_key(CAND), _image_key(REF_PIP)]
    acc = [c for c in fake.calls if "Would you use" in c[0]]
    assert acc[0][1][-1] == _image_key(CAND)
    assert acc[1][1][0] == _image_key(CAND)
    # only the prompt, the names and the rubric are text: nothing about scores or verdicts
    for text, _ in fake.calls:
        for leak in ("score", "gate", "pass", "fail", "stratum", "sha256", ".png", "kf-"):
            assert leak not in text.lower()
    assert v.alignment == "yes"
    assert v.identity("Pip") == "yes"
    assert v.acceptable == "yes"


def test_no_character_means_single_acceptable_call() -> None:
    fake = FakeVLM(answer=lambda text, keys: "No")
    v = VlmJudge(fake).judge_item("An empty road", CAND, [])
    assert [(c.question, c.order) for c in v.calls] == [
        ("alignment", "single"),
        ("acceptable", "single"),
    ]
    assert v.acceptable == "no"
    assert v.acceptable_in("reference-first") == "no"
    assert "characters look like" not in fake.calls[-1][0]


def test_order_dependent_answers_are_inconsistent_and_unparseable_is_kept() -> None:
    from studio.scoring.vlm import _image_key

    def answer(text: str, keys: list[str]) -> str:
        if "all, some, or none" in text:
            return "All, some."  # ambiguous: unparseable
        return "Yes" if keys[0] == _image_key(REF_PIP) else "No"  # follows the order

    v = VlmJudge(FakeVLM(answer=answer)).judge_item("x", CAND, [CharacterRef("Pip", REF_PIP)])
    assert v.alignment is None
    assert v.call("alignment", "single").raw == "All, some."  # type: ignore[union-attr]
    assert v.identity("Pip") == "inconsistent"
    # references first ("Reference picture of Pip:" leads) -> image keys start with the ref
    assert v.acceptable == "inconsistent"
    assert v.acceptable_in("reference-first") == "yes"
    assert v.acceptable_in("candidate-first") == "no"


def test_pair_verdict_outcomes() -> None:
    def call(ans: str | None, order: str) -> Call:
        return Call("pair", order, ans or "??", ans)  # type: ignore[arg-type]

    assert PairVerdict(call("a", "x-first"), call("b", "y-first")).outcome == "x"
    assert PairVerdict(call("b", "x-first"), call("a", "y-first")).outcome == "y"
    # always the first position: a tie (position-driven)
    assert PairVerdict(call("a", "x-first"), call("a", "y-first")).outcome == "tie"
    assert PairVerdict(call("b", "x-first"), call("b", "y-first")).outcome == "tie"
    assert PairVerdict(call(None, "x-first"), call("a", "y-first")).outcome == "unparseable"


def test_compare_swaps_positions_and_refuses_identical_images() -> None:
    fake = FakeVLM(answer=lambda text, keys: "A")
    judge = VlmJudge(fake)
    pv = judge.compare("prompt", b"x", b"y", [CharacterRef("Pip", REF_PIP)])
    assert pv.outcome == "tie"  # a judge that always says A has no preference
    assert len(fake.calls) == 2
    from studio.scoring.vlm import _image_key

    assert fake.calls[0][1] == [_image_key(REF_PIP), _image_key(b"x"), _image_key(b"y")]
    assert fake.calls[1][1] == [_image_key(REF_PIP), _image_key(b"y"), _image_key(b"x")]
    with pytest.raises(ValueError, match="identical"):
        judge.compare("prompt", b"x", b"x", [])


def test_default_fake_is_deterministic_and_a_protocol_model() -> None:
    a = VlmJudge(FakeVLM()).judge_item("p", CAND, [CharacterRef("Pip", REF_PIP)])
    b = VlmJudge(FakeVLM()).judge_item("p", CAND, [CharacterRef("Pip", REF_PIP)])
    assert a == b
    assert all(c.answer is not None for c in a.calls)
    assert isinstance(FakeVLM(), VisionLanguageModel)
    assert isinstance(InternVLModel(), VisionLanguageModel)
    assert len(RUBRIC_HASH) == 12


def test_local_model_imports_nothing_heavy_until_used() -> None:
    code = (
        "import sys; from studio.scoring.vlm import InternVLModel; m = InternVLModel(); "
        "m.model_id; print('torch' in sys.modules, 'transformers' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False False"


def test_option_probabilities_are_kept_and_mapped() -> None:
    from studio.scoring.vlm import Reply

    def answer(text: str, keys: list[str]) -> Reply:
        if "all, some, or none" in text:
            return Reply("All.", {"all": 0.7, "some": 0.2, "none": 0.1}, 0.95)
        return Reply("Yes", {"yes": 0.6, "no": 0.4}, 0.9)

    v = VlmJudge(FakeVLM(answer=answer)).judge_item("p", CAND, [])
    align = v.call("alignment", "single")
    assert align is not None
    assert align.answer == "yes"
    assert align.probs == {"yes": 0.7, "partly": 0.2, "no": 0.1}
    assert align.mass == 0.95
    assert Call.from_json(align.as_json()) == align
    # a reply without probabilities stays None (never invented)
    plain = VlmJudge(FakeVLM(answer=lambda t, k: "Yes")).judge_item("p", CAND, [])
    assert all(c.probs is None and c.mass is None for c in plain.calls)
