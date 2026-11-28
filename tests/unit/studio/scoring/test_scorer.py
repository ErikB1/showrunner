"""KeyframeScorer with the fakes: reference sets, crops, manifest annotations, events."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from kit.artifacts import FilesystemArtifactStore
from kit.runtime.events import EventEmitter, MemoryEventSink, ScoreRecorded, parse_event
from studio.media import encode_png
from studio.scoring import (
    Box,
    CharacterRefs,
    FakeAesthetic,
    FakeAlignment,
    FakeDetector,
    FakeEmbedder,
    KeyframeScorer,
    ReferenceSet,
    cosine,
    gate,
    short_query,
)


def png(seed: int) -> bytes:
    return encode_png(4, 4, bytes((seed * 7 + i) % 256 for i in range(48)))


def unit(angle_deg: float) -> list[float]:
    a = math.radians(angle_deg)
    return [math.cos(a), math.sin(a)]


class Rig:
    def __init__(self, tmp: Path) -> None:
        self.store = FilesystemArtifactStore(tmp / "artifacts")
        self.sink = MemoryEventSink()
        self.emitter = EventEmitter(
            envelope={
                "run_id": "r1",
                "invocation_id": "stage-keyframes",
                "root_invocation_id": "stage-keyframes",
                "agent": "keyframes",
                "stage": "keyframes",
            },
            seq=0,
            sinks=[self.sink],
        )

    async def put(self, seed: int) -> str:
        return (await self.store.put(png(seed), media_type="image/png")).digest


@pytest.fixture
def rig(tmp_path: Path) -> Rig:
    return Rig(tmp_path)


def test_reference_set_statistics() -> None:
    refs = ReferenceSet.of("m", ["a", "b", "c"], [unit(0), unit(60), unit(120)])
    # pairs: 60, 120 and 60 degrees apart -> cos 0.5, -0.5, 0.5
    assert refs.mean_pairwise == pytest.approx(1 / 6)
    assert refs.min_pairwise == pytest.approx(-0.5)
    assert refs.n == 3
    assert refs.similarity(unit(60)) == pytest.approx((0.5 + 1 + 0.5) / 3)
    assert refs.ratio(refs.mean_pairwise) == pytest.approx(1.0)


def test_reference_set_needs_two_similar_images() -> None:
    with pytest.raises(ValueError, match="at least two"):
        ReferenceSet.of("m", ["a"], [unit(0)])
    with pytest.raises(ValueError, match="at least two"):
        ReferenceSet.of("m", ["a", "a"], [unit(0), unit(0)])
    with pytest.raises(ValueError, match="no repeats"):
        ReferenceSet.of("m", ["a", "a", "b"], [unit(0), unit(0), unit(10)])
    with pytest.raises(ValueError, match="not similar"):
        ReferenceSet.of("m", ["a", "b"], [unit(0), unit(180)])


def test_short_query_takes_the_first_clause() -> None:
    assert short_query("a small red fox, green scarf, amber eyes") == "a small red fox"
    assert short_query("tall woman with a very long grey coat and boots") == (
        "tall woman with a very long"
    )
    with pytest.raises(ValueError, match="empty"):
        short_query("  ")


def test_cosine() -> None:
    assert cosine([1, 0], [0, 2]) == 0
    assert cosine([1, 1], [2, 2]) == pytest.approx(1)
    with pytest.raises(ValueError, match="zero vector"):
        cosine([0, 0], [1, 0])


async def test_score_writes_the_manifest_and_emits_an_event(rig: Rig) -> None:
    refs = [await rig.put(i) for i in (1, 2, 3)]
    good, bad = await rig.put(10), await rig.put(11)
    embedder = FakeEmbedder(
        {
            # references 20 degrees apart: mutual cosine ~0.94 / 0.77
            **dict(zip(refs, [unit(0), unit(20), unit(40)], strict=True)),
            good: unit(20),
            bad: unit(80),
        }
    )
    # FakeEmbedder keys on the digest of the bytes, so crops of the same image share the
    # vector: give the detector no boxes for these images (whole-image path) ...
    detector = FakeDetector({d: [] for d in [*refs, good, bad]})
    scorer = KeyframeScorer(
        rig.store,
        alignment=FakeAlignment({good: 0.4, bad: 0.3}),
        identity=embedder,
        aesthetic=FakeAesthetic({good: 6.0, bad: 5.0}),
        detector=detector,
    )
    mira = await scorer.character_refs("Mira", refs, query="a small red fox")
    assert mira.references.cropped == (False, False, False)
    s_good = await scorer.score(
        good, prompt="Mira in snow", characters=[mira], events=rig.emitter, parent_span_id="s"
    )
    s_bad = await scorer.score(bad, prompt="Mira in snow", characters=[mira], events=rig.emitter)

    c = s_good.character("Mira")
    assert c is not None
    assert c.ratio > 1.0  # closer to the references than they are to each other
    assert not c.detected
    bad_c = s_bad.character("Mira")
    assert bad_c is not None
    assert bad_c.ratio < 0.8

    manifest = await rig.store.manifest(good)
    scores: Any = manifest.annotations["scores"]
    assert scores["alignment"] == 0.4
    assert scores["aesthetic"] == 6.0
    assert scores["prompt"] == "Mira in snow"
    mira_json = scores["characters"]["Mira"]
    assert mira_json["detected"] is False
    assert mira_json["references"]["n"] == 3
    assert scores["models"]["alignment"] == "fake-alignment"

    events = [e for e in rig.sink.events if isinstance(e, ScoreRecorded)]
    assert [e.artifact for e in events] == [good, bad]
    assert events[0].scores["alignment"] == 0.4
    assert events[0].scores["consistency_ratio:Mira"] == pytest.approx(c.ratio)
    assert events[0].models["consistency:Mira"] == "fake-embedder"
    assert events[0].parent_span_id == "s"
    assert events[0].span_id == f"score/{good[:16]}"
    assert parse_event(events[0].model_dump(mode="json")) == events[0]

    decision = gate([s_bad, s_good])
    assert decision.best == good
    assert decision.verdict(bad).failures[0].subject == "Mira"


async def test_crops_pick_the_box_closest_to_the_references(rig: Rig) -> None:
    refs = [await rig.put(i) for i in (1, 2)]
    shot = await rig.put(20)
    near, far = Box(0, 0, 2, 2, 0.5), Box(2, 2, 4, 4, 0.9)

    class BoxEmbedder(FakeEmbedder):
        def embed(
            self, images: Sequence[bytes], boxes: Sequence[Box | None] | None = None
        ) -> list[list[float]]:
            out: list[list[float]] = []
            for i, image in enumerate(images):
                box = boxes[i] if boxes is not None else None
                if box == near:
                    out.append(unit(5))
                elif box == far:
                    out.append(unit(90))
                else:
                    out.extend(super().embed([image]))
            return out

    embedder = BoxEmbedder({refs[0]: unit(0), refs[1]: unit(10)})
    detector = FakeDetector({shot: [near, far], refs[0]: [], refs[1]: []})
    scorer = KeyframeScorer(
        rig.store,
        alignment=FakeAlignment(),
        identity=embedder,
        aesthetic=FakeAesthetic(),
        detector=detector,
    )
    mira = await scorer.character_refs("Mira", refs, query="a fox")
    result = await scorer.score(shot, prompt="p", characters=[mira])
    c = result.character("Mira")
    assert c is not None
    assert c.detected
    assert c.box == near  # not the detector's top box: the one that looks like Mira
    assert detector.queries == ["a fox", "a fox", "a fox"]
    annotation: Any = (await rig.store.manifest(shot)).annotations["scores"]
    assert annotation["characters"]["Mira"]["box"] == [0, 0, 2, 2, 0.5]


async def test_style_scores_against_style_references(rig: Rig) -> None:
    refs = [await rig.put(i) for i in (1, 2)]
    shot = await rig.put(30)
    style = FakeEmbedder({refs[0]: unit(0), refs[1]: unit(30), shot: unit(15)}, name="fake-csd")
    scorer = KeyframeScorer(
        rig.store,
        alignment=FakeAlignment(),
        identity=FakeEmbedder(),
        aesthetic=FakeAesthetic(),
        style=style,
    )
    look = await scorer.style_refs(refs)
    result = await scorer.score(shot, prompt="p", style=look, events=rig.emitter)
    assert result.style is not None
    assert result.style.ratio > 1.0
    assert result.characters == ()
    (event,) = rig.sink.events
    assert isinstance(event, ScoreRecorded)
    assert event.models["style"] == "fake-csd"
    scores: Any = (await rig.store.manifest(shot)).annotations["scores"]
    assert scores["style"]["references"]["n"] == 2


async def test_style_needs_a_style_embedder(rig: Rig) -> None:
    refs = [await rig.put(i) for i in (1, 2)]
    scorer = KeyframeScorer(
        rig.store, alignment=FakeAlignment(), identity=FakeEmbedder(), aesthetic=FakeAesthetic()
    )
    with pytest.raises(ValueError, match="no style embedder"):
        await scorer.style_refs(refs)
    look = ReferenceSet.of("m", refs, [unit(0), unit(10)])
    with pytest.raises(ValueError, match="no style embedder"):
        await scorer.score(refs[0], prompt="p", style=look)


async def test_non_finite_identity_or_style_scores_are_refused(rig: Rig) -> None:
    refs = [await rig.put(i) for i in (1, 2)]
    shot = await rig.put(50)

    class NanEmbedder(FakeEmbedder):
        def embed(
            self, images: Sequence[bytes], boxes: Sequence[Box | None] | None = None
        ) -> list[list[float]]:
            return [[float("nan"), 1.0] if img == png(50) else unit(0) for img in images]

    for kw in (
        {"identity": NanEmbedder()},
        {"identity": FakeEmbedder(dimension=2), "style": NanEmbedder()},
    ):
        scorer = KeyframeScorer(
            rig.store,
            alignment=FakeAlignment(),
            aesthetic=FakeAesthetic(),
            **kw,  # type: ignore[arg-type]
        )
        refs_set = ReferenceSet.of("m", refs, [unit(0), unit(10)])
        mira = CharacterRefs("Mira", None, refs_set)
        style = refs_set if "style" in kw else None
        with pytest.raises(ValueError, match="returned nan"):
            await scorer.score(shot, prompt="p", characters=[mira], style=style)
    assert "scores" not in (await rig.store.manifest(shot)).annotations


async def test_rescoring_replaces_the_scores(rig: Rig) -> None:
    shot = await rig.put(40)
    alignment = FakeAlignment({shot: 0.1})
    scorer = KeyframeScorer(
        rig.store, alignment=alignment, identity=FakeEmbedder(), aesthetic=FakeAesthetic()
    )
    await rig.store.annotate(shot, "gate", {"passed": True})
    await scorer.score(shot, prompt="first")
    alignment.scores[shot] = 0.2
    await scorer.score(shot, prompt="second")
    manifest = await rig.store.manifest(shot)
    assert manifest.annotations["scores"]["alignment"] == 0.2
    assert manifest.annotations["scores"]["prompt"] == "second"
    assert manifest.annotations["gate"] == {"passed": True}  # other namespaces untouched


def test_default_fake_embeddings_always_make_a_valid_reference_set() -> None:
    embedder = FakeEmbedder()
    images = [png(i) for i in range(40)]
    vectors = embedder.embed(images)
    assert all(cosine(a, b) > 0 for a in vectors for b in vectors)
    for i in range(0, 40, 2):  # any pair of default vectors is a valid reference set
        ReferenceSet.of("fake", [str(i), str(i + 1)], vectors[i : i + 2])


def test_fakes_are_deterministic() -> None:
    a, b = png(1), png(2)
    assert FakeAlignment().score("x", [a, b]) == FakeAlignment().score("x", [a, b])
    assert FakeAlignment().score("x", [a]) != FakeAlignment().score("y", [a])
    assert FakeEmbedder().embed([a]) == FakeEmbedder().embed([a])
    whole, crop = FakeEmbedder().embed([a, a], [None, Box(0, 0, 2, 2, 1.0)])
    assert whole != crop
    assert all(4.0 <= s < 6.0 for s in FakeAesthetic().score([a, b]))
    with pytest.raises(ValueError, match="not a box"):
        Box(2, 0, 2, 4, 1.0)


async def test_identity_score_is_the_identity_part_of_score(rig: Rig) -> None:
    refs = [await rig.put(i) for i in (1, 2, 3)]
    cand = await rig.put(10)
    embedder = FakeEmbedder(
        {**dict(zip(refs, [unit(0), unit(20), unit(40)], strict=True)), cand: unit(30)}
    )
    scorer = KeyframeScorer(
        rig.store,
        alignment=FakeAlignment({cand: 0.5}),
        identity=embedder,
        aesthetic=FakeAesthetic({cand: 6.0}),
        detector=FakeDetector({d: [] for d in [*refs, cand]}),
    )
    mira = await scorer.character_refs("Mira", refs, query="a small red fox")
    alone = scorer.identity_score(await rig.store.get(cand), mira)
    assert (await rig.store.manifest(cand)).annotations == {}  # no annotation, no event
    full = await scorer.score(cand, prompt="Mira", characters=[mira])
    assert full.characters == (alone,)
