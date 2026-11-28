"""The VLM judge: a small multimodal model answers the labelling page's rubric questions.

The same three questions a person answers on the labelling page (``serve/labelling.py``,
:mod:`evals.labels`), per keyframe candidate:

* **alignment**: does the image show what the shot's prompt describes? yes / partly / no
  (asked as all / some / none of it: :data:`ALIGNMENT_WORDS`)
* **identity**, per expected character: is it the same character as in the reference
  picture? yes / no / absent (not in the frame)
* **acceptable**: would you use this image as the shot's keyframe? yes / no

and one pairwise question for comparing pipeline versions (:mod:`evals.pairwise`): which
of two images is the better keyframe for this prompt and these references? A / B.

What the judge sees
-------------------
Only images (as bytes) and the texts of :data:`RUBRIC`: the shot's prompt, the
characters' names, and one reference picture per character (the first image the
labelling page shows for that character: the image the generator was conditioned on,
else the first scoring reference). Never scores, gate verdicts, strata, digests or file
names. The model sees each image letterboxed to a square (:data:`PREPROCESS`).

Order swaps
-----------
Wherever the judge sees an ordered set of images (a reference and the candidate; two
candidates A and B) it is asked twice, once in each order, as two real model calls
(:class:`ItemVerdict`, :class:`PairVerdict`). A combined answer exists only when both
orders give the same answer; otherwise it is ``"inconsistent"`` (an item) or a
position-driven ``tie`` (a pair: each order picked the image in the same position).
Single-image questions (alignment; acceptable when no character is expected) are asked
once.

Parsing
-------
:func:`parse_answer` is strict: the first word of the reply must be one of the options
(for letters, an optional leading "image"), and a word answer that also names another
option ("All, some.") is ambiguous. Anything else is ``None``: **unparseable**, kept
with its raw text, counted and reported, never mapped to a default verdict.

Models
------
:class:`FakeVLM` (deterministic, no dependencies) for the offline tests;
:class:`InternVLModel`, ``OpenGVLab/InternVL3-1B-hf`` at a pinned revision, local
(``media`` extra: torch, transformers, pillow; imported on first use; weights from the
Hugging Face cache only). How it was chosen: ``evals/reports/vlm-judge-*.md`` (notes).

:data:`RUBRIC_HASH` is the sha256 of every text the judge is given, the parse rule and the
preprocessing: a stored verdict is reused only for the same model id and the same hash
(:mod:`evals.vlm_judge`).
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import inspect
import io
import json
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

__all__ = [
    "INTERNVL3_1B",
    "PREPROCESS",
    "RUBRIC",
    "RUBRIC_HASH",
    "Call",
    "CharacterRef",
    "FakeVLM",
    "InternVLModel",
    "ItemVerdict",
    "PairVerdict",
    "Part",
    "Reply",
    "VisionLanguageModel",
    "VlmJudge",
    "parse_answer",
]

INTERNVL3_1B = ("OpenGVLab/InternVL3-1B-hf", "014c0583a0d4bedf29fbe2dbff4f865eb998e171")
PREPROCESS = "letterbox to a square on mid grey, then 448x448 (one tile per image)"
MAX_NEW_TOKENS = 6

Part = str | bytes
"""A prompt part: text, or an image as encoded bytes (PNG / JPEG)."""

ALIGNMENT_OPTIONS = ("yes", "partly", "no")
ALIGNMENT_WORDS = {"all": "yes", "some": "partly", "none": "no"}
"""The alignment question is asked as all / some / none of the prompt shown (asked as
yes / partly / no, InternVL3-1B answered "Yes, partly." to most items; asked for one word
more firmly, "Yes" to all): the reply word maps to the labelling page's answer."""
IDENTITY_OPTIONS = ("yes", "no", "absent")
ACCEPTABLE_OPTIONS = ("yes", "no")
PAIR_OPTIONS = ("a", "b")

RUBRIC: dict[str, str] = {
    "candidate": "Keyframe image:",
    "reference": "Reference picture of {name}:",
    "alignment": (
        'Shot prompt: "{prompt}"\n'
        "How much of what the shot prompt describes does the keyframe image show: all of "
        "it, some of it, or none of it? Answer with one word: all, some, or none."
    ),
    "alignment_map": "all -> yes, some -> partly, none -> no",
    "identity_ref_first": (
        "Image 1 is a reference picture of {name}. Image 2 is a keyframe. "
        "Is {name} in image 2 the same character as in image 1? If {name} is not in "
        "image 2, answer absent. Answer with exactly one word: yes, no, or absent."
    ),
    "identity_candidate_first": (
        "Image 1 is a keyframe. Image 2 is a reference picture of {name}. "
        "Is {name} in image 1 the same character as in image 2? If {name} is not in "
        "image 1, answer absent. Answer with exactly one word: yes, no, or absent."
    ),
    "image_1": "Image 1:",
    "image_2": "Image 2:",
    "acceptable": (
        'Shot prompt: "{prompt}"\n'
        "Would you use the keyframe image as the keyframe of this shot: it shows the "
        "shot prompt well enough{and_characters}? Answer with exactly one word: yes or no."
    ),
    "acceptable_characters": " and the characters look like their reference pictures",
    "pair_a": "Image A:",
    "pair_b": "Image B:",
    "pair": (
        'Shot prompt: "{prompt}"\n'
        "Which image is the better keyframe for this shot: it shows the shot prompt "
        "better{and_characters}? Answer with exactly one letter: A or B."
    ),
    "pair_characters": " and the characters look more like their reference pictures",
    "parse_rule": (
        "first word must be an option (letters: an optional leading 'image'); a word "
        "answer naming another option too is ambiguous; else unparseable"
    ),
    "reference_rule": "one reference per character: the conditioning image, else the first",
    "preprocess": PREPROCESS,
    "max_new_tokens": str(MAX_NEW_TOKENS),
}
RUBRIC_HASH = hashlib.sha256(json.dumps(RUBRIC, sort_keys=True).encode()).hexdigest()[:12]


# =========================================================================== the model


@runtime_checkable
class VisionLanguageModel(Protocol):
    """A multimodal model: an interleaved list of texts and images in, a short text out
    (greedy, deterministic), with the first reply token's probability per option when the
    model can give it."""

    @property
    def model_id(self) -> str: ...

    def generate(
        self,
        parts: Sequence[Part],
        *,
        options: Sequence[str] = (),
        max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> Reply: ...


@dataclass(frozen=True)
class Reply:
    text: str
    option_probs: dict[str, float] | None = None
    """P(option) from the first generated token's distribution, renormalised over the
    options (each option's first token, with and without a leading space, lower / title /
    upper case); None when the model does not give it."""
    option_mass: float | None = None
    """The probability mass those tokens had before renormalising (how much of the
    model's first-token choice the options cover)."""


def _image_key(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


@dataclass
class FakeVLM:
    """Deterministic stand-in. ``answer(text, image_keys)`` decides the reply (``text``:
    the joined text parts; ``image_keys``: a short sha256 of each image, in order);
    default: a hash of both picks the first word of the options the text lists."""

    answer: Callable[[str, list[str]], str | Reply] | None = None
    model_id: str = "fake-vlm"
    calls: list[tuple[str, list[str]]] = field(default_factory=list)

    def generate(
        self,
        parts: Sequence[Part],
        *,
        options: Sequence[str] = (),
        max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> Reply:
        text = "\n".join(p for p in parts if isinstance(p, str))
        keys = [_image_key(p) for p in parts if isinstance(p, bytes)]
        self.calls.append((text, keys))
        if self.answer is not None:
            out = self.answer(text, keys)
            return out if isinstance(out, Reply) else Reply(out)
        if "one letter: A or B" in text:
            choices: Sequence[str] = ("A", "B")
        elif "all, some, or none" in text:
            choices = tuple(ALIGNMENT_WORDS)
        elif "yes, no, or absent" in text:
            choices = IDENTITY_OPTIONS
        else:
            choices = ACCEPTABLE_OPTIONS
        h = int(hashlib.sha256((text + "|".join(keys)).encode()).hexdigest()[:8], 16)
        return Reply(choices[h % len(choices)].capitalize() + ".")


def _torch() -> Any:
    return importlib.import_module("torch")


class InternVLModel:
    """``OpenGVLab/InternVL3-1B-hf`` (MIT; 1.8 GB in the cache), local, greedy.

    The ``-hf`` checkpoint is transformers-native (no remote code). Its processor class
    wants torchvision for its video half, which the ``media`` extra does not install; the
    prompt is built here instead, as the processor does: the chat template puts one
    ``<IMG_CONTEXT>`` per image, replaced by ``<img>`` + 256 context tokens + ``</img>``;
    pixels from the PIL image processor with one 448x448 tile per image. bfloat16 on
    CUDA, float32 on CPU. Loaded on the first call; :meth:`unload` frees the GPU.

    :attr:`model_id` names the weights, the precision and a hash of this class's source
    (prompt building, letterbox): float32 on the CPU and bfloat16 on CUDA can differ in
    greedy output, so their verdicts are never mixed."""

    def __init__(self, device: str = "cuda", repo: tuple[str, str] = INTERNVL3_1B) -> None:
        self._repo, self._revision = repo
        self._device = device
        self._lock = threading.Lock()
        self._parts: tuple[Any, Any, Any] | None = None

    @property
    def precision(self) -> str:
        return "bf16" if self._device.startswith("cuda") else "fp32"

    @property
    def model_id(self) -> str:
        code = hashlib.sha256(inspect.getsource(InternVLModel).encode()).hexdigest()[:8]
        return f"{self._repo}@{self._revision} {self.precision} code:{code}"

    def _load(self) -> tuple[Any, Any, Any]:
        if self._parts is None:
            torch = _torch()
            tf = importlib.import_module("transformers")
            got = importlib.import_module("transformers.models.got_ocr2")
            proc_cls = getattr(got, "GotOcr2ImageProcessorPil", None) or got.GotOcr2ImageProcessor
            device = self._device
            if device.startswith("cuda") and not torch.cuda.is_available():
                raise RuntimeError("CUDA is not available: pass device='cpu' (another model id)")
            dtype = torch.bfloat16 if self.precision == "bf16" else torch.float32
            kw = {"revision": self._revision, "local_files_only": True}
            tok = tf.AutoTokenizer.from_pretrained(self._repo, **kw)
            images = proc_cls.from_pretrained(self._repo, **kw)
            model = tf.AutoModelForImageTextToText.from_pretrained(self._repo, dtype=dtype, **kw)
            self._parts = (tok, images, model.to(device).eval())
        return self._parts

    def unload(self) -> None:
        with self._lock:
            self._parts = None
            gc.collect()
            torch = _torch()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @staticmethod
    def _square(data: bytes) -> Any:
        image_mod = importlib.import_module("PIL.Image")
        with image_mod.open(io.BytesIO(data)) as im:
            rgb = im.convert("RGB")
        side = max(rgb.size)
        canvas = image_mod.new("RGB", (side, side), (128, 128, 128))
        canvas.paste(rgb, ((side - rgb.width) // 2, (side - rgb.height) // 2))
        return canvas.resize((448, 448), image_mod.Resampling.BICUBIC)

    def _option_ids(self, tok: Any, option: str) -> list[int]:
        ids = set()
        for v in {option.lower(), option.capitalize(), option.upper()}:
            for text in (v, " " + v):
                enc = tok.encode(text, add_special_tokens=False)
                if enc:
                    ids.add(enc[0])
        return sorted(ids)

    def generate(
        self,
        parts: Sequence[Part],
        *,
        options: Sequence[str] = (),
        max_new_tokens: int = MAX_NEW_TOKENS,
    ) -> Reply:
        with self._lock:
            tok, processor, model = self._load()
            torch = _torch()
            content = [
                {"type": "text", "text": p} if isinstance(p, str) else {"type": "image"}
                for p in parts
            ]
            images = [self._square(p) for p in parts if isinstance(p, bytes)]
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False
            )
            ph = tok.context_image_token
            if prompt.count(ph) != len(images):
                raise RuntimeError(
                    f"chat template placed {prompt.count(ph)} image slots for {len(images)} images"
                )
            block = tok.start_image_token + ph * 256 + tok.end_image_token
            enc = tok(prompt.replace(ph, block), return_tensors="pt")
            kwargs: dict[str, Any] = {
                "input_ids": enc.input_ids.to(self._device),
                "attention_mask": enc.attention_mask.to(self._device),
            }
            if images:
                pv = processor(images=images, crop_to_patches=False, return_tensors="pt")
                kwargs["pixel_values"] = pv["pixel_values"].to(self._device, model.dtype)
            with torch.inference_mode():
                out = model.generate(
                    **kwargs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
            text = tok.decode(
                out.sequences[0, enc.input_ids.shape[1] :], skip_special_tokens=True
            ).strip()
            if not options:
                return Reply(text)
            first = torch.softmax(out.scores[0][0].float(), dim=-1)
            raw = {o: float(first[self._option_ids(tok, o)].sum()) for o in options}
            mass = sum(raw.values())
            probs = {o: v / mass for o, v in raw.items()} if mass > 0 else None
            return Reply(text, probs, mass)


# =========================================================================== parsing


def parse_answer(text: str, options: Sequence[str]) -> str | None:
    """The option ``text`` answers, or None (unparseable / ambiguous); see the module
    docstring."""
    words = re.findall(r"[a-z]+", text.lower())
    letters = all(len(o) == 1 for o in options)
    if letters and words and words[0] == "image":
        words = words[1:]
    if not words or words[0] not in options:
        return None
    if not letters and any(w in options and w != words[0] for w in words[1:]):
        return None
    if letters:
        # another option as a capital letter on its own ("A and B") is ambiguous; a
        # lower-case "a" is the article
        capitals = {w.lower() for w in re.findall(r"\b[A-Z]\b", text)}
        if capitals & set(options) - {words[0]}:
            return None
    return words[0]


# =========================================================================== the judge


@dataclass(frozen=True)
class CharacterRef:
    name: str
    reference: bytes
    """The one reference picture the judge is shown (see the module docstring)."""


@dataclass(frozen=True)
class Call:
    """One model call: which question, in which order, the raw reply and its parse."""

    question: Literal["alignment", "identity", "acceptable", "pair"]
    order: Literal["single", "reference-first", "candidate-first", "x-first", "y-first"]
    raw: str
    answer: str | None
    character: str | None = None
    probs: dict[str, float] | None = None
    """P(answer) from the first reply token, renormalised over the options (keys: the
    answers, after the alignment mapping); None when the model gives none."""
    mass: float | None = None
    """The options' share of the first token's probability before renormalising."""

    def as_json(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "order": self.order,
            "character": self.character,
            "raw": self.raw,
            "answer": self.answer,
            "probs": None
            if self.probs is None
            else {k: round(v, 6) for k, v in self.probs.items()},
            "mass": None if self.mass is None else round(self.mass, 6),
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Call:
        return cls(
            question=d["question"],
            order=d["order"],
            raw=d["raw"],
            answer=d["answer"],
            character=d.get("character"),
            probs=d.get("probs"),
            mass=d.get("mass"),
        )


def combine(a: str | None, b: str | None) -> str | None:
    """Two orders' answers: the answer when they agree; ``"inconsistent"`` when both
    parsed and differ; None when either is unparseable."""
    if a is None or b is None:
        return None
    return a if a == b else "inconsistent"


@dataclass(frozen=True)
class ItemVerdict:
    calls: tuple[Call, ...]

    def call(self, question: str, order: str, character: str | None = None) -> Call | None:
        """The call for this question, order and character (None: not asked)."""
        return next(
            (
                c
                for c in self.calls
                if c.question == question and c.order == order and c.character == character
            ),
            None,
        )

    @property
    def alignment(self) -> str | None:
        c = self.call("alignment", "single")
        return c.answer if c else None

    def identity(self, name: str) -> str | None:
        a = self.call("identity", "reference-first", name)
        b = self.call("identity", "candidate-first", name)
        return combine(a.answer if a else None, b.answer if b else None)

    @property
    def acceptable(self) -> str | None:
        single = self.call("acceptable", "single")
        if single is not None:
            return single.answer
        a = self.call("acceptable", "reference-first")
        b = self.call("acceptable", "candidate-first")
        return combine(a.answer if a else None, b.answer if b else None)

    def acceptable_in(self, order: str) -> str | None:
        """The acceptable answer of one order (the single call when there is no order)."""
        c = self.call("acceptable", "single") or self.call("acceptable", order)
        return c.answer if c else None


@dataclass(frozen=True)
class PairVerdict:
    """Both orders of one pair of distinct images x, y."""

    x_first: Call
    """x shown as image A."""
    y_first: Call

    def picks(self) -> tuple[str | None, str | None]:
        """Which image each order picked (x / y; None: unparseable)."""

        def pick(call: Call, first: str, second: str) -> str | None:
            return {"a": first, "b": second}.get(call.answer or "")

        return pick(self.x_first, "x", "y"), pick(self.y_first, "y", "x")

    @property
    def outcome(self) -> Literal["x", "y", "tie", "unparseable"]:
        """x / y: both orders picked it; tie: the orders disagree (each picked the image
        in the same position); unparseable: an order's reply did not parse."""
        p, q = self.picks()
        if p is None or q is None:
            return "unparseable"
        return "tie" if p != q else ("x" if p == "x" else "y")


@dataclass
class VlmJudge:
    """The rubric questions and the pairwise question on a :class:`VisionLanguageModel`."""

    model: VisionLanguageModel
    max_new_tokens: int = MAX_NEW_TOKENS

    def _ask(
        self,
        question: Literal["alignment", "identity", "acceptable", "pair"],
        order: Literal["single", "reference-first", "candidate-first", "x-first", "y-first"],
        parts: Sequence[Part],
        options: Sequence[str],
        character: str | None = None,
        mapping: Mapping[str, str] | None = None,
    ) -> Call:
        reply = self.model.generate(parts, options=options, max_new_tokens=self.max_new_tokens)
        answer = parse_answer(reply.text, options)
        probs = reply.option_probs
        if mapping is not None:
            answer = None if answer is None else mapping[answer]
            probs = None if probs is None else {mapping[k]: v for k, v in probs.items()}
        return Call(question, order, reply.text, answer, character, probs, reply.option_mass)

    @staticmethod
    def _refs(characters: Sequence[CharacterRef]) -> list[Part]:
        out: list[Part] = []
        for ch in characters:
            out += [RUBRIC["reference"].format(name=ch.name), ch.reference]
        return out

    def judge_item(
        self, prompt: str, candidate: bytes, characters: Sequence[CharacterRef]
    ) -> ItemVerdict:
        """Every rubric question for one candidate: 1 + 2 x characters + (2, or 1 without
        characters) model calls."""
        calls = [
            self._ask(
                "alignment",
                "single",
                [RUBRIC["candidate"], candidate, RUBRIC["alignment"].format(prompt=prompt)],
                tuple(ALIGNMENT_WORDS),
                mapping=ALIGNMENT_WORDS,
            )
        ]
        for ch in characters:
            calls.append(
                self._ask(
                    "identity",
                    "reference-first",
                    [
                        RUBRIC["image_1"],
                        ch.reference,
                        RUBRIC["image_2"],
                        candidate,
                        RUBRIC["identity_ref_first"].format(name=ch.name),
                    ],
                    IDENTITY_OPTIONS,
                    ch.name,
                )
            )
            calls.append(
                self._ask(
                    "identity",
                    "candidate-first",
                    [
                        RUBRIC["image_1"],
                        candidate,
                        RUBRIC["image_2"],
                        ch.reference,
                        RUBRIC["identity_candidate_first"].format(name=ch.name),
                    ],
                    IDENTITY_OPTIONS,
                    ch.name,
                )
            )
        question = RUBRIC["acceptable"].format(
            prompt=prompt,
            and_characters=RUBRIC["acceptable_characters"] if characters else "",
        )
        cand: list[Part] = [RUBRIC["candidate"], candidate]
        if not characters:
            calls.append(self._ask("acceptable", "single", [*cand, question], ACCEPTABLE_OPTIONS))
        else:
            refs = self._refs(characters)
            calls.append(
                self._ask(
                    "acceptable", "reference-first", [*refs, *cand, question], ACCEPTABLE_OPTIONS
                )
            )
            calls.append(
                self._ask(
                    "acceptable", "candidate-first", [*cand, *refs, question], ACCEPTABLE_OPTIONS
                )
            )
        return ItemVerdict(tuple(calls))

    def pair_call(
        self,
        prompt: str,
        first: bytes,
        second: bytes,
        characters: Sequence[CharacterRef],
        order: Literal["x-first", "y-first"],
    ) -> Call:
        """One order of the pairwise question: ``first`` shown as image A."""
        question = RUBRIC["pair"].format(
            prompt=prompt, and_characters=RUBRIC["pair_characters"] if characters else ""
        )
        parts = [
            *self._refs(characters),
            RUBRIC["pair_a"],
            first,
            RUBRIC["pair_b"],
            second,
            question,
        ]
        return self._ask("pair", order, parts, PAIR_OPTIONS)

    def compare(
        self, prompt: str, x: bytes, y: bytes, characters: Sequence[CharacterRef]
    ) -> PairVerdict:
        """Both orders (two model calls). Identical images are refused: they are no
        comparison."""
        if x == y:
            raise ValueError("the two images are identical: not a comparison")
        return PairVerdict(
            self.pair_call(prompt, x, y, characters, "x-first"),
            self.pair_call(prompt, y, x, characters, "y-first"),
        )
