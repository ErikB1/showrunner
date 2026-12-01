"""OFFLINE TEST MODEL: a deterministic stand-in for an LLM, for scripted CLI runs and tests.

``showrunner run --provider offline`` runs the pipeline on this model instead of a real
one, with the RAG fakes (:class:`~studio.rag.FakeEmbedder`, :class:`~studio.rag.FakeReranker`)
in schemas of their own, so the CLI (and the kill-and-resume test in
``tests/postgres/test_pipeline_cli.py``) works without a network, keys, a model server or
model downloads. It is **not a model**: it answers each stage's prompts by rule, from the
prompt text alone, so any process gives the same answer to the same prompt (which is
what makes a resumed run deterministic).

==========================  ==============================================================
prompt                      answer
==========================  ==============================================================
``interview/question``      a fixed question for the field the prompt names
``interview/extract``       nothing from the initial request (so every field is asked);
                            from an answer, only the field just asked, parsed from the
                            answer ("30 seconds" → 30, lists split at commas / semicolons,
                            "none" → ``[]``, a character as ``Name: description``)
``interview/default``       a fixed proposal for a field the client left to us
``research/agent``          tool calls, decided from the message roles only: no tool
                            message yet: ``search(<the brief's request>)`` (library); the
                            last tool message answers a search and no ``keep`` call was
                            made yet: ``keep`` the first two passage ids it shows, in
                            one turn; otherwise the answer ``Done.``
``plot/outline``            a three-beat outline built from the brief
``script/write``            the suggested number of scenes, durations adding up exactly
                            to the brief's, every must-have in the visuals, short
                            narration, each scene citing a retrieved passage; the
                            client's notes (after a revise) go into the last scene
``script/critic``           every model-judged criterion passed
``storyboard/bible``        the brief's style references as the style, the brief's
                            characters with their descriptions as their looks
``storyboard/shots``        the suggested number of shots, durations adding up exactly to
                            the scene's, framings that alternate, every bible character
                            on screen, the scene's narration split across the shots; the
                            client's notes (after a revise) go into the last scene's last
                            shot
``keyframes/revise``        the current image prompt with :data:`REVISION_MARK` appended
``keyframes/subject``       ``"character"``
==========================  ==============================================================

Keyframes. :func:`offline_images` is the :class:`~studio.media.FakeImageProvider`
(deterministic PNGs, fictional $0.004 per image) and :func:`offline_scorer` a
:class:`~studio.scoring.KeyframeScorer` on deterministic fakes, with one rule so that the
offline pipeline exercises the gate's retry: the alignment fake scores a prompt that
contains "medium shot" and not :data:`REVISION_MARK` below the gate's floor (the offline
storyboard's second shot of each scene), every other prompt above it; identity and style
embeddings share one strong common component, so references are alike and candidates
match them (ratio about 1).

It is a :class:`~kit.testing.ScriptedModel` (provider ``offline``), so calls go through
the real adapter base class (structured-output validation, usage hooks, the ledger).
Usage is a deterministic estimate (four characters per token) and is priced with the
**fictional** price in :data:`OFFLINE_PRICES` (so the ledger has non-zero, checkable
costs); no dollar figure of an offline run means anything.

Test hook: ``SHOWRUNNER_OFFLINE_HANG_AT_CALL`` set to ``n`` (the n-th model call made by
this process), to a prompt name (``script/write``: the first call with that prompt) or to
``<prompt>#k`` (``storyboard/shots#2``: the k-th call with that prompt) makes that call
print ``OFFLINE MODEL: hanging in call n (<prompt>)`` and wait until the process is
killed, so a test can kill it in the middle of a step. The wait blocks only that call
(an ``await``), not the event loop: calls running in parallel with it (the storyboard's
shot writers) finish, and their results are saved, before the kill.
``SHOWRUNNER_OFFLINE_HANG_AT_IMAGE`` set to ``n`` makes the n-th image provider call of
this process print ``OFFLINE IMAGES: hanging in image n`` and wait the same way (the call
is counted, not answered: its job stays ``running`` and is reclaimed by the resume).

The media tail (:func:`offline_media`): narration from :class:`~studio.media.FakeSpeechProvider`
(one tone per word at 2.5 words a second, a fictional price per character), music from
:class:`~studio.media.FakeMusicProvider` (a chord, a fictional price per second), and the
**real** ffmpeg providers for the clips (Ken-Burns, $0) and the assembly, at a tiny size
(:data:`OFFLINE_VIDEO`: 160x90 for 16:9), so an offline run ends with a real, playable mp4
(ffmpeg is required). ``SHOWRUNNER_OFFLINE_HANG_AT_MEDIA`` set to ``<model>#<n>``
(``fake-speech#2``, ``fake-music#1``, ``ken-burns#3``, ``assemble#1``) makes that media
call print ``OFFLINE MEDIA: hanging in <model> call <n>`` and wait until killed.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

from kit.artifacts import ArtifactStore, digest_of
from kit.llm.pricing import PriceTable, parse_price_data
from kit.llm.types import Request, Role, TextBlock, ToolCallBlock, ToolResultBlock, Usage
from kit.testing import ScriptedModel, ScriptedReply, json_reply, reply, tool_call
from studio.graph import MediaSetup
from studio.media import FakeImageProvider, JobRunner, MediaRequest
from studio.media.assembly import AssemblyProvider
from studio.media.fake import FakeMusicProvider, FakeSpeechProvider
from studio.media.ffmpeg import KenBurnsProvider
from studio.media.types import GeneratedMedia
from studio.scoring import Box, FakeAesthetic, FakeDetector, KeyframeScorer
from studio.stages.clips import VideoConfig
from studio.stages.interview import DEFAULT_PROMPT, EXTRACT_PROMPT, QUESTION_PROMPT
from studio.stages.keyframes import REVISE_PROMPT, SUBJECT_PROMPT, FakeImages
from studio.stages.plot import OUTLINE_PROMPT
from studio.stages.research import AGENT_PROMPT as RESEARCH_AGENT_PROMPT
from studio.stages.script import CRITIC_PROMPT, WRITE_PROMPT
from studio.stages.storyboard import BIBLE_PROMPT, SHOTS_PROMPT

__all__ = [
    "CORPUS_SCHEMA",
    "HANG_ENV",
    "HANG_IMAGE_ENV",
    "HANG_MEDIA_ENV",
    "OFFLINE_MODEL",
    "OFFLINE_PRICES",
    "OFFLINE_PROVIDER",
    "OFFLINE_VIDEO",
    "QUESTIONS",
    "REVISION_MARK",
    "USER_SCHEMA",
    "OfflineAlignment",
    "OfflineEmbedder",
    "offline_images",
    "offline_media",
    "offline_model",
    "offline_price_table",
    "offline_responder",
    "offline_scorer",
    "parse_answer",
]

OFFLINE_PROVIDER = "offline"
OFFLINE_MODEL = "offline-interview"
HANG_ENV = "SHOWRUNNER_OFFLINE_HANG_AT_CALL"
HANG_IMAGE_ENV = "SHOWRUNNER_OFFLINE_HANG_AT_IMAGE"
HANG_MEDIA_ENV = "SHOWRUNNER_OFFLINE_HANG_AT_MEDIA"
REVISION_MARK = "(revised: the subject plainly in frame)"
CORPUS_SCHEMA = "rag_offline"
"""Retrieval schema of offline runs (the bundled corpus, embedded by ``FakeEmbedder``);
never the real index's ``rag``."""
USER_SCHEMA = "rag_offline_user"
"""The users' reference material of offline runs."""

OFFLINE_PRICES: dict[str, Any] = {
    "schema_version": 1,
    "models": [
        {
            "provider": OFFLINE_PROVIDER,
            "model": OFFLINE_MODEL,
            "prices": [
                {
                    "effective_from": "2020-01-01",
                    "source": "https://example.invalid/offline-test-model",
                    "checked": "2026-11-26",
                    "note": "FICTIONAL price of the offline test model (not a real model).",
                    "tokens": {"input": "10", "output": "20"},
                }
            ],
        }
    ],
}

QUESTIONS: dict[str, str] = {
    "audience": "Who is the video for?",
    "tone": "What mood should it have?",
    "style_references": "Which visual styles, artists or films should it draw on?",
    "duration_s": "How long should it be, in seconds?",
    "aspect_ratio": "Which aspect ratio: 16:9, 9:16 or 1:1?",
    "characters": "Who is in it? (Name: description; separate several with ';')",
    "must_have": "Anything that must appear?",
    "must_avoid": "Anything to keep out?",
}

_STEPS = 10_000
"""Script length: far more calls than any run makes."""

_FIELD = re.compile(r'asks only for the field "(\w+)"')
_ASKED = re.compile(r"^You asked about (\w+): ", re.MULTILINE)
_ANSWER = re.compile(r"^Client's answer: (.*)$", re.MULTILINE)
_BRIEF = re.compile(r"^Creative brief \(JSON\): (.*)$", re.MULTILINE)
_OUTLINE = re.compile(r"^Plot outline \(JSON\): (.*)$", re.MULTILINE)
_PASSAGE = re.compile(r'<passage n="(\d+)"')
_PLAN = re.compile(r"Suggested: (\d+) scenes of about (\d+) seconds")
_CRITERION = re.compile(r"^- (\w+): ", re.MULTILINE)
_SCRIPT = re.compile(r"^Approved script \(JSON\): (.*)$", re.MULTILINE)
_SCENE = re.compile(r"^Scene (\d+) \(JSON\): (.*)$", re.MULTILINE)
_SCENE_OF = re.compile(r"^You storyboard scene (\d+) of (\d+)", re.MULTILINE)
_SHOT_PLAN = re.compile(r"Suggested: (\d+) shot")
_CAST = re.compile(r"^Characters \(the only ones.*?:\n((?:- .*\n)+)", re.MULTILINE)
_NOTES_HEAD = re.compile(r"^.*\bclient\b.*\b(?:changes|asks for)\b.*:[ \t]*$", re.MULTILINE)
"""The line introducing the client's notes in the writer prompt (then one ``- `` line each)."""
_NONE = frozenset({"none", "nothing", "no", "n/a", "-"})
_LISTS = frozenset({"style_references", "must_have", "must_avoid"})


def offline_price_table() -> PriceTable:
    return PriceTable.from_files([parse_price_data(OFFLINE_PRICES, origin="serve/offline.py")])


def parse_answer(field: str, answer: str) -> Any:
    """The field's value in ``answer`` (``None``: not given)."""
    text = answer.strip()
    if field == "duration_s":
        number = re.search(r"\d+", text)
        return int(number.group()) if number else None
    if field in _LISTS or field == "characters":
        if text.lower().rstrip(".") in _NONE:
            return []
        items = [p.strip() for p in re.split(r"[;,]" if field in _LISTS else r";", text)]
        items = [p for p in items if p]
        if field in _LISTS:
            return items
        characters = []
        for item in items:
            name, _, description = item.partition(":")
            characters.append({"name": name.strip(), "description": description.strip() or item})
        return characters
    return text or None


def _json_line(pattern: re.Pattern[str], text: str) -> dict[str, Any]:
    match = pattern.search(text)
    return json.loads(match.group(1)) if match else {}


def _words(text: str, limit: int) -> str:
    return " ".join(text.split()[:limit])


def _interview(prompt: str, text: str) -> Any:
    if prompt == QUESTION_PROMPT:
        match = _FIELD.search(text)
        field = match.group(1) if match else ""
        return {"question": QUESTIONS.get(field, f"What about {field}?")}
    asked, answer = _ASKED.search(text), _ANSWER.search(text)
    if asked is None or answer is None:
        return {}  # the initial request: ask about everything
    value = parse_answer(asked.group(1), answer.group(1))
    return {} if value is None else {asked.group(1): value}


_DEFAULTS: dict[str, Any] = {
    "audience": "a general audience",
    "tone": "warm",
    "style_references": ["hand-drawn animation"],
    "duration_s": 30,
    "aspect_ratio": "16:9",
    "characters": [],
    "must_have": [],
    "must_avoid": [],
}
_DEFAULT_FIELD = re.compile(r'The client left "(\w+)" to you')


def _default(text: str) -> Any:
    match = _DEFAULT_FIELD.search(text)
    field = match.group(1) if match else ""
    return {field: _DEFAULTS[field]} if field in _DEFAULTS else {}


def _outline(text: str) -> Any:
    brief = _json_line(_BRIEF, text)
    names = [c["name"] for c in brief.get("characters") or []] or ["the hero"]
    place = ", ".join(brief.get("must_have") or []) or "the opening image"
    return {
        "title": _words(f"{names[0]} and the {brief.get('tone', 'quiet')} day", 8)[:80],
        "logline": f"{names[0]} sets out, meets a change, and comes home changed."[:300],
        "beats": [
            f"{names[0]} is introduced in {place}."[:300],
            f"Something unexpected changes {names[0]}'s day."[:300],
            f"{names[0]} finds a way through and the day ends warmly."[:300],
        ],
    }


def _script(text: str) -> Any:
    brief = _json_line(_BRIEF, text)
    outline = _json_line(_OUTLINE, text)
    duration = int(brief.get("duration_s") or 30)
    plan = _PLAN.search(text)
    count = int(plan.group(1)) if plan else 3
    numbers = sorted({int(n) for n in _PASSAGE.findall(text)})
    beats = list(outline.get("beats") or ["The story unfolds."])
    style = ", ".join(brief.get("style_references") or []) or "a simple style"
    must = ", ".join(brief.get("must_have") or [])
    notes = _notes(text)
    base, extra = divmod(duration, count)
    scenes = []
    for i in range(count):
        seconds = base + (1 if i < extra else 0)
        beat = beats[min(i, len(beats) - 1)]
        visuals = f"{beat} Drawn as {style}."
        if i == 0 and must:
            visuals += f" We see {must}."
        if i == count - 1 and notes:
            visuals += " Changed as asked: " + "; ".join(notes) + "."
        scenes.append(
            {
                "duration_s": seconds,
                "visuals": visuals[:300],
                "narration": _words(beat, int(2.5 * seconds)),
                "citations": [numbers[i % len(numbers)]] if numbers else [],
            }
        )
    return {"title": outline.get("title") or "Untitled", "scenes": scenes}


def _verdict(text: str) -> Any:
    criteria = text.split("Judge the draft against each of these criteria:", 1)[-1]
    names = _CRITERION.findall(criteria)
    return {
        "scores": [
            {"criterion": n, "score": 5, "passed": True, "notes": "offline test model: passed"}
            for n in names
        ],
        "revision_notes": [],
    }


def _notes(text: str) -> list[str]:
    """The client's notes in a prompt (the ``- `` lines after the line introducing them)."""
    notes: list[str] = []
    head = _NOTES_HEAD.search(text)
    if head is not None:
        for line in text[head.end() :].splitlines()[1:]:
            if not line.startswith("- "):
                break
            notes.append(line[2:].strip())
    return notes


def _bible(text: str) -> Any:
    brief = _json_line(_BRIEF, text)
    style = ", ".join(brief.get("style_references") or []) or "a simple style"
    return {
        "style": f"Drawn as {style}, soft light, a {brief.get('tone', 'calm')} palette."[:300],
        "characters": [
            {"name": c["name"], "role": "a character of the brief", "look": c["description"][:300]}
            for c in brief.get("characters") or []
        ],
    }


_FRAMINGS = ("wide shot, eye level", "medium shot, low angle", "close-up, slow push-in")


def _shots(text: str) -> Any:
    found = _SCENE.search(text)
    scene = (
        json.loads(found.group(2)) if found else {"duration_s": 4, "visuals": "", "narration": ""}
    )
    number = int(found.group(1)) if found else 1
    of = _SCENE_OF.search(text)
    last = of is not None and of.group(1) == of.group(2)
    plan = _SHOT_PLAN.search(text)
    count = int(plan.group(1)) if plan else 1
    cast = _CAST.search(text)
    names = [
        line[2:].split(":", 1)[0].strip()
        for line in (cast.group(1).splitlines() if cast else [])
        if not line.startswith("- (none")
    ]
    seconds = int(scene.get("duration_s") or 4)
    base, extra = divmod(seconds, count)
    spoken = str(scene.get("narration") or "").split()
    per = math.ceil(len(spoken) / count) if spoken else 0
    setting = (str(scene.get("visuals") or "").split(".")[0] or f"scene {number}")[:200]
    notes = _notes(text) if last else []
    shots = []
    for i in range(count):
        action = f"Scene {number}, shot {i + 1}: {setting}."
        if notes and i == count - 1:
            action += " Changed as asked: " + "; ".join(notes) + "."
        shots.append(
            {
                "duration_s": base + (1 if i < extra else 0),
                "framing": _FRAMINGS[i % len(_FRAMINGS)],
                "characters": names,
                "setting": setting,
                "action": action[:300],
                "image_prompt": f"{_FRAMINGS[i % len(_FRAMINGS)]} of {setting}"[:400],
                "narration": " ".join(spoken[i * per : (i + 1) * per]),
            }
        )
    return {"shots": shots}


_CURRENT_PROMPT = re.compile(r"^Current image prompt: (.*)$", re.MULTILINE)


def _revise(text: str) -> Any:
    found = _CURRENT_PROMPT.search(text)
    current = found.group(1).strip() if found else "the shot"
    return {"image_prompt": f"{current} {REVISION_MARK}"}


_RULES: dict[str, Callable[[str, str], Any]] = {
    QUESTION_PROMPT: _interview,
    EXTRACT_PROMPT: _interview,
    DEFAULT_PROMPT: lambda _prompt, text: _default(text),
    OUTLINE_PROMPT: lambda _prompt, text: _outline(text),
    WRITE_PROMPT: lambda _prompt, text: _script(text),
    CRITIC_PROMPT: lambda _prompt, text: _verdict(text),
    BIBLE_PROMPT: lambda _prompt, text: _bible(text),
    SHOTS_PROMPT: lambda _prompt, text: _shots(text),
    REVISE_PROMPT: lambda _prompt, text: _revise(text),
    SUBJECT_PROMPT: lambda _prompt, _text: {"subject": "character"},
}


def _usage(request: Request, value: Any) -> Usage:
    prompt_chars = sum(len(m.text) for m in request.messages)
    return Usage(input_tokens=prompt_chars // 4 + 1, output_tokens=len(repr(value)) // 4 + 1)


def _reply(value: Any, request: Request) -> ScriptedReply:
    return json_reply(value, usage=_usage(request, value))


_REQUEST_LINE = re.compile(r"^Request: (.*)$", re.MULTILINE)
_PASSAGE_ID = re.compile(r'<passage id="(p\d+)"')


def _research(request: Request) -> ScriptedReply:
    """The ``research/agent`` rule of the module docstring (message roles only)."""
    messages = request.messages
    calls = [
        b
        for m in messages
        if m.role is Role.ASSISTANT
        for b in m.content
        if isinstance(b, ToolCallBlock)
    ]
    if not any(m.role is Role.TOOL for m in messages):
        found = _REQUEST_LINE.search(messages[0].text)
        query = (found.group(1) if found else "short film").strip()[:200] or "short film"
        args: dict[str, Any] = {"query": query, "scope": "library"}
        return reply(tool_calls=[tool_call("search", args)], usage=_usage(request, args))
    last_tool = max(i for i, m in enumerate(messages) if m.role is Role.TOOL)
    asked = messages[last_tool - 1] if last_tool > 0 else None
    searched = asked is not None and any(
        isinstance(b, ToolCallBlock) and b.name == "search" for b in asked.content
    )
    if searched and not any(c.name == "keep" for c in calls):
        shown = "".join(
            c.text
            for b in messages[last_tool].content
            if isinstance(b, ToolResultBlock)
            for c in b.content
            if isinstance(c, TextBlock)
        )
        ids = _PASSAGE_ID.findall(shown)[:2]
        if ids:
            keeps = [
                tool_call("keep", {"passage_id": i, "reason": "offline test model"}) for i in ids
            ]
            return reply(tool_calls=keeps, usage=_usage(request, ids))
    return reply("Done.", usage=_usage(request, "Done."))


def offline_responder() -> Callable[[Request], ScriptedReply]:
    """The rule-based answer function (a ``ScriptedModel`` step); see the module
    docstring."""

    def respond(request: Request) -> ScriptedReply:
        prompt = request.metadata.get("prompt", "")
        if prompt == RESEARCH_AGENT_PROMPT:
            return _research(request)
        rule = _RULES.get(prompt)
        if rule is None:
            raise ValueError(f"the offline test model has no rule for prompt {prompt!r}")
        text = "\n".join(m.text for m in request.messages)
        return _reply(rule(prompt, text), request)

    return respond


class _OfflineModel(ScriptedModel):
    """The rules, plus the hang hook (read once, when the model is built)."""

    def __init__(self) -> None:
        respond = offline_responder()
        super().__init__([respond] * _STEPS, model=OFFLINE_MODEL, provider=OFFLINE_PROVIDER)
        self.hang = os.environ.get(HANG_ENV) or ""
        self.made = 0
        self.by_prompt: Counter[str] = Counter()

    async def _send(self, payload: Request) -> Any:
        self.made += 1
        prompt = payload.metadata.get("prompt", "")
        self.by_prompt[prompt] += 1
        k, hang = self.by_prompt[prompt], self.hang
        if hang and hang in (str(self.made), f"{prompt}#{k}", prompt if k == 1 else None):
            print(f"OFFLINE MODEL: hanging in call {self.made} ({prompt})", flush=True)
            await asyncio.Event().wait()  # until killed (the test facility above)
        return await super()._send(payload)


def offline_model() -> ScriptedModel:
    """The offline test model (see the module docstring)."""
    return _OfflineModel()


# =========================================================================== keyframes


def offline_images() -> FakeImages:
    """The offline image model (with the image hang hook, see the module docstring)."""
    hang = os.environ.get(HANG_IMAGE_ENV) or ""
    calls = 0

    async def on_call(_request: MediaRequest) -> None:
        nonlocal calls
        calls += 1
        if hang and hang == str(calls):
            print(f"OFFLINE IMAGES: hanging in image {calls}", flush=True)
            await asyncio.Event().wait()  # until killed

    return FakeImages(FakeImageProvider(on_call=on_call))


def _unit(material: str) -> float:
    h = hashlib.sha256(material.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / 2**64


class OfflineAlignment:
    """Alignment fake with the retry rule of the module docstring."""

    name = "offline-alignment"

    def score(self, prompt: str, images: Sequence[bytes]) -> list[float]:
        low = "medium shot" in prompt and REVISION_MARK not in prompt
        return [0.005 if low else 0.25 + 0.5 * _unit(f"{prompt}\0{digest_of(i)}") for i in images]


class OfflineEmbedder:
    """Unit vectors with one strong shared component (references alike, ratio ~1)."""

    def __init__(self, name: str = "offline-embedder", dimension: int = 8) -> None:
        self.name = name
        self.dimension = dimension

    def embed(
        self, images: Sequence[bytes], boxes: Sequence[Box | None] | None = None
    ) -> list[list[float]]:
        out = []
        for i, image in enumerate(images):
            box = boxes[i] if boxes is not None else None
            material = f"{digest_of(image)}\0{box.as_json() if box else ''}"
            v = [3.0] + [_unit(f"{material}\0{d}") - 0.5 for d in range(1, self.dimension)]
            norm = math.sqrt(sum(x * x for x in v))
            out.append([x / norm for x in v])
        return out


def offline_scorer(store: ArtifactStore) -> KeyframeScorer:
    """The offline keyframe scorer (see the module docstring)."""
    return KeyframeScorer(
        store,
        alignment=OfflineAlignment(),
        identity=OfflineEmbedder(),
        aesthetic=FakeAesthetic(),
        detector=FakeDetector(),
        style=OfflineEmbedder("offline-style"),
    )


# =========================================================================== media tail

OFFLINE_VIDEO = VideoConfig(long_side=160)
"""Offline runs: tiny clips (160x90 for 16:9)."""


class _Hang:
    """Wraps a media provider: the call named by ``SHOWRUNNER_OFFLINE_HANG_AT_MEDIA``
    (``<model>#<n>``, counted per model in this process) hangs until the process is
    killed; every other call is passed through."""

    def __init__(self, inner: Any, counts: Counter[str], hang: str) -> None:
        self._inner = inner
        self._counts = counts
        self._hang = hang

    @property
    def name(self) -> str:
        return str(self._inner.name)

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._inner, attr)

    async def generate(self, request: MediaRequest, *, idempotency_key: str) -> GeneratedMedia:
        self._counts[request.model] += 1
        n = self._counts[request.model]
        if self._hang == f"{request.model}#{n}":
            print(f"OFFLINE MEDIA: hanging in {request.model} call {n}", flush=True)
            await asyncio.Event().wait()  # until killed
        return await self._inner.generate(request, idempotency_key=idempotency_key)


def offline_media(runner: JobRunner, progress: Callable[[str], None] | None = None) -> MediaSetup:
    """The offline media tail (see the module docstring); ``runner``: the run's job runner
    (its artifact store holds the keyframes)."""
    hang = os.environ.get(HANG_MEDIA_ENV) or ""
    counts: Counter[str] = Counter()
    store = runner.artifacts

    def wrap(provider: Any) -> Any:
        return _Hang(provider, counts, hang) if hang else provider

    return MediaSetup(
        speech=wrap(FakeSpeechProvider()),
        music=wrap(FakeMusicProvider()),
        ken_burns=wrap(KenBurnsProvider(store)),
        assembler=wrap(AssemblyProvider(store)),
        runner=runner,
        video=OFFLINE_VIDEO,
        progress=progress,
    )
