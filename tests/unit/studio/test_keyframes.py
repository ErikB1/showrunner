"""The keyframes stage on fakes: references, candidates, scores, the gate, prompt revision,
the best failing candidate, loose character names, the budget, deterministic requests, a
second pass that replays the first from the job table at $0, and the GPU phase order.

Everything is offline: :class:`~studio.media.FakeImageProvider` behind the in-memory job
table, deterministic scoring fakes, and a ``ScriptedModel`` that answers the revision
prompt by appending ``REVISED`` to the current prompt. The alignment fake fails a prompt
containing ``BAD`` (unless it was ``REVISED``) or every prompt (``fail_all``).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from kit.artifacts import FilesystemArtifactStore, digest_of
from kit.llm.ledger import Ledger, MemorySink
from kit.llm.pricing import PriceTable
from kit.llm.types import Request
from kit.runtime import (
    ApprovalDecided,
    ArtifactAccepted,
    BudgetTripped,
    MediaJobCacheHit,
    MediaJobStarted,
    MemoryEventSink,
    ScoreRecorded,
)
from kit.testing import ScriptedModel, ScriptedReply, json_reply
from studio.media import FakeImageProvider, JobRunner, MemoryJobStore
from studio.schemas import CharacterBible, Shot, ShotList, Storyboard
from studio.scoring import Box, FakeAesthetic, FakeDetector, GateConfig, KeyframeScorer
from studio.stages.keyframes import (
    REVISE_PROMPT,
    SUBJECT_PROMPT,
    FakeImages,
    KeyframesConfig,
    KeyframesStage,
    KeyframesWork,
    compose_prompt,
    match_character,
    scores_from_json,
    scores_to_json,
)

PRICE = Decimal("0.004")
CONFIG = KeyframesConfig(candidates=2, max_attempts=2, references_per_character=3, long_side=24)

BIBLE = CharacterBible.model_validate(
    {
        "style": "Film noir, hard low-key light, black and white.",
        "characters": [
            {"name": "Ray Vance", "role": "the detective", "look": "a tall man in a trench coat"},
            {"name": "Lola", "role": "the singer", "look": "a woman in a sequinned dress"},
        ],
    }
)


def shot(sid: str, characters: list[str], prompt: str) -> Shot:
    scene = int(sid[2:4])
    return Shot(
        id=sid,
        scene=scene,
        duration_s=4,
        framing="wide shot",
        characters=characters,
        setting="the docks at night",
        action="Something happens.",
        image_prompt=prompt,
        narration="",
    )


def storyboard(*shots: Shot) -> Storyboard:
    return Storyboard(bible=BIBLE, shot_list=ShotList(shots=list(shots)))


GOOD = storyboard(
    shot("sc01-sh01", ["Ray Vance"], "Ray Vance under a street lamp"),
    shot("sc01-sh02", ["Lola", "Ray Vance"], "Lola sings to Ray Vance"),
    shot("sc02-sh01", [], "The empty pier in the fog"),
)
MIXED = storyboard(
    shot("sc01-sh01", ["Ray Vance"], "Ray Vance under a street lamp"),
    shot("sc01-sh02", ["Lola"], "BAD Lola on a dim stage"),
    shot("sc02-sh01", [], "The empty pier in the fog"),
)


def _unit(material: str) -> float:
    return int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "big") / 2**64


class Alignment:
    name = "test-alignment"

    def __init__(self, log: list[str], *, fail_all: bool = False) -> None:
        self.log = log
        self.fail_all = fail_all
        self.unloads = 0

    def score(self, prompt: str, images: Sequence[bytes]) -> list[float]:
        self.log.append("score")
        bad = self.fail_all or ("BAD" in prompt and "REVISED" not in prompt)
        return [0.001 if bad else 0.3 + 0.5 * _unit(digest_of(i)) for i in images]

    def unload(self) -> None:
        self.unloads += 1
        self.log.append("unload:scorer")


class Embedder:
    """Vectors with a shared component: references alike, candidates close to them."""

    def __init__(self, name: str) -> None:
        self.name = name

    def embed(
        self, images: Sequence[bytes], boxes: Sequence[Box | None] | None = None
    ) -> list[list[float]]:
        out = []
        for image in images:
            v = [3.0] + [_unit(f"{digest_of(image)}{d}") - 0.5 for d in range(5)]
            n = math.sqrt(sum(x * x for x in v))
            out.append([x / n for x in v])
        return out


class LoggingImages(FakeImages):
    def __init__(self, provider: FakeImageProvider, log: list[str]) -> None:
        super().__init__(provider)
        self.log = log

    def unload(self) -> None:
        self.log.append("unload:images")


def revise_responder(log: list[str]) -> Callable[[Request], ScriptedReply]:
    """Revisions append REVISED; a subject is "subject of <name>" ("" for Ada)."""

    def respond(request: Request) -> ScriptedReply:
        log.append("llm")
        text = "\n".join(m.text for m in request.messages)
        if request.metadata.get("prompt") == SUBJECT_PROMPT:
            name = request.metadata["character"]
            return json_reply({"subject": "" if name == "Ada" else f"subject of {name}"})
        assert request.metadata.get("prompt") == REVISE_PROMPT
        current = re.search(r"^Current image prompt: (.*)$", text, re.MULTILINE)
        assert current is not None
        return json_reply({"image_prompt": f"{current.group(1)} REVISED"})

    return respond


class Rig:
    """One stage on fakes, with everything a test looks at."""

    def __init__(
        self,
        tmp: Path,
        *,
        fail_all: bool = False,
        jobs: MemoryJobStore | None = None,
        config: KeyframesConfig = CONFIG,
    ) -> None:
        self.log: list[str] = []
        self.artifacts = FilesystemArtifactStore(tmp / "artifacts")
        self.jobs = jobs or MemoryJobStore()
        self.ledger_sink = MemorySink()
        self.ledger = Ledger(table=PriceTable(), sinks=[self.ledger_sink])

        def on_call(_r: Any) -> None:
            self.log.append("image")

        self.provider = FakeImageProvider(price_per_image=PRICE, on_call=on_call)
        self.alignment = Alignment(self.log, fail_all=fail_all)
        self.scorer = KeyframeScorer(
            self.artifacts,
            alignment=self.alignment,
            identity=Embedder("test-identity"),
            aesthetic=FakeAesthetic(),
            detector=FakeDetector(size=24),
            style=Embedder("test-style"),
        )
        self.model = ScriptedModel([revise_responder(self.log)] * 50)
        self.events = MemoryEventSink()

        async def release() -> None:
            self.log.append("release:llm")

        self.stage = KeyframesStage(
            self.model,
            images=LoggingImages(self.provider, self.log),
            scorer=self.scorer,
            runner=JobRunner(self.jobs, self.artifacts, self.ledger),
            config=config,
            event_sinks=[self.events],
            release_llm=release,
        )

    async def run(
        self,
        board: Storyboard,
        *,
        run_id: str = "run-1",
        max_dollars: Decimal | None = None,
        prior: KeyframesWork | None = None,
    ) -> KeyframesWork:
        work = self.stage.new_work(
            board, run_id=run_id, aspect_ratio="16:9", max_dollars=max_dollars, prior=prior
        )
        return await self.stage.run(work, prior=prior)

    def revisions(self) -> list[Request]:
        return [r for r in self.model.requests if r.metadata.get("prompt") == REVISE_PROMPT]

    def subjects(self) -> list[Request]:
        return [r for r in self.model.requests if r.metadata.get("prompt") == SUBJECT_PROMPT]

    def media_entries(self, pass_number: int = 1) -> list[Any]:
        return [
            e
            for e in self.ledger.entries
            if e.media is not None and e.labels.get("keyframes_pass") == str(pass_number)
        ]


def images_of(result: KeyframesWork) -> int:
    refs = sum(len(r.digests) for r in result.references)
    return refs + sum(len(a.candidates) for s in result.shots for a in s.attempts)


# =========================================================================== behaviour


async def test_every_shot_passes_on_the_first_attempt(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    result = await rig.run(GOOD)
    assert result.done
    assert result.budget_trip is None
    assert [s.status for s in result.shots] == ["passed"] * 3
    assert all(len(s.attempts) == 1 for s in result.shots)
    assert all(len(s.attempts[0].candidates) == 2 for s in result.shots)
    assert rig.revisions() == []
    # one subject call per character; its answer is the detector query of the crops
    assert [r.metadata["character"] for r in rig.subjects()] == ["Ray Vance", "Lola"]
    assert result.subject_calls == 2
    assert result.reference("Lola").query == "subject of Lola"  # type: ignore[union-attr]
    # 3 references per character, 2 candidates per shot; each priced once
    assert [len(r.digests) for r in result.references] == [3, 3]
    assert rig.provider.calls == images_of(result) == 6 + 6
    assert result.generated == 12
    assert result.cache_hits == 0
    assert rig.ledger.cost(run_id="run-1") == 12 * PRICE
    # conditioning: the first reference, identity scored against the other two
    ray = result.reference("Ray Vance")
    assert ray is not None
    assert ray.conditioning == ray.digests[0]
    assert ray.scoring == ray.digests[1:]
    two = result.shots[1]
    assert two.attempts[0].references == [
        result.reference("Lola").conditioning,  # type: ignore[union-attr]
        ray.conditioning,
    ]
    assert result.shots[2].attempts[0].references == []
    # the accepted keyframe is the gate's best of its attempt, with its scores
    for s in result.shots:
        best = s.attempts[0].best
        assert s.accepted == best
        assert s.accepted_attempt == 1
        cand = s.candidate(best or "")
        assert cand is not None
        assert cand.passed
        assert cand.scores is not None
        assert {c["name"] for c in cand.scores["characters"]} == set(s.characters)
    # the request prompt carries the looks and the style word for word
    assert two.attempts[0].request_prompt == compose_prompt(
        "Lola sings to Ray Vance", [BIBLE.characters[1], BIBLE.characters[0]], BIBLE.style
    )
    assert BIBLE.characters[0].look in two.attempts[0].request_prompt
    # a score recorded for every candidate before its acceptance; every acceptance once
    order = [(type(e).__name__, getattr(e, "artifact", "")) for e in rig.events.events]
    accepted = [a for t, a in order if t == "ArtifactAccepted"]
    assert accepted == [s.accepted for s in result.shots]
    for digest in accepted:
        first_score = order.index(("ScoreRecorded", digest))
        assert first_score < order.index(("ArtifactAccepted", digest))
    labels = {e.labels.get("role") for e in rig.media_entries()}
    assert labels == {"reference", "candidate"}
    assert all(e.labels["stage"] == "keyframes" for e in rig.media_entries())


async def test_a_failing_shot_is_revised_and_passes_on_the_next_attempt(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    result = await rig.run(MIXED)
    first, bad, third = result.shots
    assert (first.status, third.status) == ("passed", "passed")
    assert len(first.attempts) == len(third.attempts) == 1
    assert bad.status == "passed"
    assert bad.accepted_attempt == 2
    one, two = bad.attempts
    assert not any(c.passed for c in one.candidates)
    assert all("does not match the prompt" in c.failures[0] for c in one.candidates)
    assert two.revision == "model"
    assert two.prompt == "BAD Lola on a dim stage REVISED"
    assert two.revised_for
    assert "does not match the prompt" in two.revised_for[0]
    assert len(rig.revisions()) == 1 == result.revision_calls
    # the revision call saw the gate's reason and is labelled
    req = rig.revisions()[0]
    assert "does not match the prompt" in req.messages[-1].text
    assert (req.metadata["shot"], req.metadata["attempt"]) == ("sc01-sh02", "2")
    # new seeds for the new attempt: 2 more images
    assert rig.provider.calls == 3 + 3 + 3 * 2 + 2


async def test_a_shot_that_never_passes_keeps_its_best_failing_candidate(tmp_path: Path) -> None:
    rig = Rig(tmp_path, fail_all=True)
    result = await rig.run(MIXED)
    assert [s.status for s in result.shots] == ["failed"] * 3
    for s in result.shots:
        assert len(s.attempts) == 2  # bounded: the first prompt and one revision
        assert not s.passed
        assert s.accepted is not None
        cand = s.candidate(s.accepted)
        assert cand is not None
        assert cand.passed is False
    accepted = [e for e in rig.events.events if isinstance(e, ArtifactAccepted)]
    assert [(e.subject, e.passed) for e in accepted] == [(s.id, False) for s in result.shots]
    assert result.revision_calls == 3


async def test_a_shot_failing_only_identity_is_not_revised(tmp_path: Path) -> None:
    # a prompt revision did not fix identity-only failures (keyframes eval: 0/10, 1/14):
    # such a shot ends with its best failing candidate, no LLM call, no second attempt
    rig = Rig(tmp_path)
    rig.stage.gate = GateConfig(min_character_ratio=99.0)  # every identity check fails
    result = await rig.run(MIXED)
    ray, lola, pier = result.shots
    assert pier.status == "passed"  # no character: nothing to fail
    assert ray.status == "failed"
    assert len(ray.attempts) == 1
    assert all(
        c.failures and all("does not look like the character" in f for f in c.failures)
        for c in ray.attempts[0].candidates
    )
    # Lola's prompt also fails alignment: that shot is revised as before
    assert len(lola.attempts) == 2
    assert lola.attempts[1].revision == "model"
    assert [r.metadata["shot"] for r in rig.revisions()] == ["sc01-sh02"]
    assert result.revision_calls == 1


async def test_names_without_a_bible_entry_are_extras_not_a_crash(tmp_path: Path) -> None:
    board = storyboard(
        shot("sc01-sh01", ["Ray", "the crowd", "LOLA"], "Ray and Lola in a crowd"),
        shot("sc01-sh02", ["Nobody Known"], "A stranger on the pier"),
    )
    rig = Rig(tmp_path)
    result = await rig.run(board)
    one, two = result.shots
    assert (one.characters, one.extras) == (["Ray Vance", "Lola"], ["the crowd"])
    assert (two.characters, two.extras) == ([], ["Nobody Known"])
    assert result.done
    assert all(s.accepted for s in result.shots)
    cand = one.candidate(one.accepted or "")
    assert cand is not None
    assert cand.scores is not None
    assert [c["name"] for c in cand.scores["characters"]] == ["Ray Vance", "Lola"]


def test_match_character() -> None:
    bible = CharacterBible.model_validate(
        {
            "style": "x",
            "characters": [
                {"name": "Ray Vance", "role": "r", "look": "l"},
                {"name": "The Boy", "role": "r", "look": "l"},
                {"name": "Volunteer 1", "role": "r", "look": "l"},
                {"name": "Volunteer 2", "role": "r", "look": "l"},
            ],
        }
    )
    found = {n: (c.name if (c := match_character(bible, n)) else None) for n in [
        "ray vance", "Ray", "Vance", "boy", "the boy", "Volunteer", "team", "", "a"
    ]}  # fmt: skip
    assert found == {
        "ray vance": "Ray Vance",
        "Ray": "Ray Vance",
        "Vance": "Ray Vance",
        "boy": "The Boy",
        "the boy": "The Boy",
        "Volunteer": None,  # ambiguous
        "team": None,
        "": None,
        "a": None,
    }


async def test_the_budget_stops_the_stage_and_is_never_overrun(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    ceiling = PRICE * 9  # 6 references, then 3 of the 6 candidates
    result = await rig.run(GOOD, max_dollars=ceiling)
    assert result.done
    assert result.budget_trip is not None
    assert "dollars" in result.budget_trip
    assert rig.ledger.cost(run_id="run-1") == ceiling  # checked before every image
    assert rig.provider.calls == 9
    statuses = [s.status for s in result.shots]
    assert statuses[0] == "passed"  # its two candidates were made
    assert statuses[2] == "no_keyframe"
    assert statuses[1] in ("passed", "failed")  # one candidate made, then the stop
    trips = [e for e in rig.events.events if isinstance(e, BudgetTripped)]
    assert trips
    assert trips[0].where == "before_media"
    after = rig.events.events.index(trips[0])
    assert not any(isinstance(e, MediaJobStarted) for e in rig.events.events[after:])
    assert result.revision_calls == 0


async def test_a_budget_reached_by_the_references_leaves_every_shot_without_a_keyframe(
    tmp_path: Path,
) -> None:
    rig = Rig(tmp_path)
    result = await rig.run(GOOD, max_dollars=PRICE * 2)
    assert result.done
    assert result.budget_trip is not None
    assert [s.status for s in result.shots] == ["no_keyframe"] * 3
    assert rig.provider.calls == 2


async def test_requests_depend_on_the_content_not_the_run(tmp_path: Path) -> None:
    a, b = Rig(tmp_path / "a"), Rig(tmp_path / "b")
    first = await a.run(MIXED, run_id="run-a")
    second = await b.run(MIXED, run_id="run-b")
    assert [r.key for r in a.provider.requests] == [r.key for r in b.provider.requests]
    assert [s.accepted for s in first.shots] == [s.accepted for s in second.shots]
    seeds = [c.seed for s in first.shots for at in s.attempts for c in at.candidates]
    assert len(set(seeds)) == len(seeds)  # every candidate its own seed


async def test_a_second_pass_hits_the_cache_for_every_image_and_costs_nothing(
    tmp_path: Path,
) -> None:
    rig = Rig(tmp_path)
    first = await rig.run(MIXED)
    calls, revisions, scored = rig.provider.calls, len(rig.model.requests), rig.alignment.log
    n_scores = scored.count("score")
    first_cost = rig.ledger.cost(run_id="run-1")
    assert first_cost == calls * PRICE
    assert calls == images_of(first) == 14

    rig.events.clear()
    second = await rig.run(MIXED, prior=first)
    assert second.pass_number == 2
    assert rig.provider.calls == calls  # no image provider call
    assert len(rig.model.requests) == revisions  # no LLM call: revision and subjects reused
    assert [r.query for r in second.references] == [r.query for r in first.references]
    assert rig.alignment.log.count("score") == n_scores  # no scorer call: scores reused
    entries = rig.media_entries(2)
    assert len(entries) == images_of(second) == calls
    assert all(e.cache_hit for e in entries)
    assert sum((e.cost.total for e in entries if e.cost), Decimal(0)) == 0
    assert rig.ledger.cost(run_id="run-1") == first_cost
    assert second.generated == 0
    assert second.cache_hits == calls
    hits = [e for e in rig.events.events if isinstance(e, MediaJobCacheHit)]
    assert len(hits) == calls
    assert not any(isinstance(e, MediaJobStarted | ScoreRecorded) for e in rig.events.events)
    # the same decisions, from the same numbers
    assert [(s.id, s.status, s.accepted, s.accepted_attempt) for s in second.shots] == [
        (s.id, s.status, s.accepted, s.accepted_attempt) for s in first.shots
    ]
    assert second.shots[1].attempts[1].revision == "reused"
    assert all(c.scores_reused for s in second.shots for a in s.attempts for c in a.candidates)


async def test_phases_free_the_gpu_before_the_next_model_loads(tmp_path: Path) -> None:
    rig = Rig(tmp_path)
    await rig.run(MIXED)
    log = [x for i, x in enumerate(rig.log) if i == 0 or rig.log[i - 1] != x]

    def freed_between(before: str, after: str, freed: str) -> None:
        last: str | None = None
        seen_free = False
        for item in log:
            if item == before:
                last, seen_free = before, False
            elif item == freed:
                seen_free = True
            elif item == after and last == before:
                assert seen_free, f"{after} after {before} without {freed}: {log}"
                last = None

    freed_between("image", "score", "unload:images")
    freed_between("score", "image", "unload:scorer")
    freed_between("image", "llm", "unload:images")
    freed_between("score", "llm", "unload:scorer")
    freed_between("llm", "image", "release:llm")
    freed_between("llm", "score", "release:llm")
    # phases across shots: references, every shot's candidates, all scores, one LLM block,
    # the revised shot's candidates, their scores
    work = [x for x in rig.log if x in ("image", "score", "llm")]
    blocks = [x for i, x in enumerate(work) if i == 0 or work[i - 1] != x]
    # subjects (LLM), references and candidates, scores, the revision, its candidates, scores
    assert blocks == ["llm", "image", "score", "llm", "image", "score"]
    assert rig.log.count("llm") == 2 + 1
    # the storyboard's LLM is released before any image
    assert rig.log.index("release:llm") < rig.log.index("image")


def test_scores_round_trip_exactly() -> None:
    from studio.scoring import CandidateScores, CharacterScore, StyleScore

    s = CandidateScores(
        artifact="a" * 64,
        prompt="p",
        alignment=0.1 + 0.2,
        aesthetic=5.123456789012345,
        characters=(
            CharacterScore("Ray", 0.7, 0.7 / 0.9, 0.9, True, "a man", Box(1, 2, 3, 4, 0.55)),
            CharacterScore("Lola", 0.3, 0.3 / 0.8, 0.8, False, None, None),
        ),
        style=StyleScore(0.5, 0.5 / 0.6, 0.6),
    )
    assert scores_from_json(scores_to_json(s)) == s


def test_frame_sizes_keep_the_pixel_budget_of_the_16_9_frame() -> None:
    from studio.media import flux2
    from studio.stages.keyframes import FluxImages, frame_size

    assert frame_size("16:9", 64) == (64, 36)
    assert frame_size("9:16", 64) == (36, 64)
    assert frame_size("1:1", 64) == (48, 48)
    flux = FluxImages(object())
    sizes = {a: flux.size(a, 768) for a in ("16:9", "9:16", "1:1")}
    assert sizes == {"16:9": (768, 432), "9:16": (432, 768), "1:1": (576, 576)}
    for w, h in sizes.values():
        assert w % 16 == h % 16 == 0
        assert w * h <= flux2.MAX_PIXELS
    assert flux.max_references == 2 < flux2.MAX_REFERENCES  # VRAM headroom on 8 GB


def test_the_storyboard_approval_event_type_is_known() -> None:
    assert ApprovalDecided.model_fields["decisions"]


async def test_each_revision_is_its_own_step_so_a_kill_repays_at_most_one(
    tmp_path: Path,
) -> None:
    rig = Rig(tmp_path, fail_all=True)
    work = rig.stage.new_work(MIXED, run_id="run-1", aspect_ratio="16:9")
    while work.phase != "revise":
        work = await rig.stage.step(work)
    after_one = await rig.stage.step(work)  # the checkpoint a killed process leaves
    assert after_one.phase == "revise"
    assert [len(s.attempts) for s in after_one.shots] == [2, 1, 1]
    assert len(rig.revisions()) == 1
    # a new process continues from that checkpoint: the finished revision is not redone
    again = Rig(tmp_path, fail_all=True, jobs=rig.jobs)
    result = await again.stage.run(after_one)
    assert len(again.revisions()) == 2
    assert [len(s.attempts) for s in result.shots] == [2, 2, 2]
    assert [s.status for s in result.shots] == ["failed"] * 3


async def test_a_character_the_subject_call_cannot_name_is_scored_on_whole_images(
    tmp_path: Path,
) -> None:
    bible = CharacterBible.model_validate(
        {
            "style": "Watercolour.",
            "characters": [{"name": "Ada", "role": "r", "look": "(age 8) a girl with pigtails"}],
        }
    )
    board = Storyboard(
        bible=bible, shot_list=ShotList(shots=[shot("sc01-sh01", ["Ada"], "Ada in a park")])
    )
    result = await Rig(tmp_path).run(board)
    (one,) = result.shots
    cand = one.candidate(one.accepted or "")
    assert cand is not None
    assert cand.scores is not None
    assert cand.scores["characters"][0]["query"] is None
    assert cand.scores["characters"][0]["detected"] is False


async def test_two_shots_with_the_same_prompt_get_different_images(tmp_path: Path) -> None:
    board = storyboard(
        shot("sc01-sh01", ["Lola"], "Lola on a stage"),
        shot("sc01-sh02", ["Lola"], "Lola on a stage"),
    )
    rig = Rig(tmp_path)
    result = await rig.run(board)
    one, two = result.shots
    assert one.accepted != two.accepted
    assert rig.provider.calls == 6 + 2 * 2


async def test_a_box_far_smaller_than_the_frame_is_not_the_character(tmp_path: Path) -> None:
    from kit.artifacts import FilesystemArtifactStore as Store
    from studio.media import encode_png
    from studio.scoring import FakeAlignment, FakeEmbedder

    store = Store(tmp_path)
    images = [
        encode_png(64, 64, bytes((i * 7 + k) % 256 for k in range(64 * 64 * 3))) for i in range(3)
    ]
    d = [(await store.put(img, media_type="image/png")).digest for img in images]
    tiny = {d[2]: [Box(0, 0, 8, 8, 0.9)]}  # 1.6% of the frame: an eye, not the character
    scorer = KeyframeScorer(
        store,
        alignment=FakeAlignment(),
        identity=FakeEmbedder(),
        aesthetic=FakeAesthetic(),
        detector=FakeDetector(tiny),
    )
    refs = await scorer.character_refs("Ray", d[:2], query="man")
    assert all(refs.references.cropped)  # the default box: a quarter of the frame
    scores = await scorer.score(d[2], prompt="p", characters=[refs])
    assert scores.characters[0].detected is False  # the whole image was scored instead


async def test_each_subject_call_is_its_own_step_so_a_kill_repays_at_most_one(
    tmp_path: Path,
) -> None:
    rig = Rig(tmp_path)
    work = rig.stage.new_work(GOOD, run_id="run-1", aspect_ratio="16:9")
    one = await rig.stage.step(work)
    assert (one.phase, one.subjects) == ("subjects", {"Ray Vance": "subject of Ray Vance"})
    two = await rig.stage.step(one)
    assert two.phase == "references"
    assert len(two.subjects) == 2
    assert len(rig.subjects()) == 2
    # a new process continues from the checkpoint after the subjects: no subject call again
    again = Rig(tmp_path, jobs=rig.jobs)
    result = await again.stage.run(two)
    assert again.subjects() == []
    assert [r.query for r in result.references] == ["subject of Ray Vance", "subject of Lola"]
