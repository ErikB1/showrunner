"""Typed artifacts the studio stages pass to each other.

This module holds the creative brief (the output of the interview stage), the passages
retrieved for a run, the plot outline, the script, and the storyboard (character bible
and shot list); the shot manifest is added by its stage.

* :class:`CreativeBrief` is the validated brief. Every field is required and checked, so
  "the brief validates" means something concrete (bounded duration, an aspect ratio from a
  fixed set, non-empty text, typed character entries).
* :class:`BriefDraft` is the partial brief collected during the interview: every field is
  optional and loosely typed, so it can hold what the user said even when that is not yet
  valid (a 600-second duration, a "4:3" aspect ratio).
* :func:`brief_problems` is the deterministic completeness check: what is still missing or
  invalid in a draft, one human-readable :class:`FieldProblem` per field, in a fixed order.
  The interview asks about the first problem and stops when the list is empty.
* :class:`SourcePassage` is one passage the research stage retrieved for a run, numbered
  as the writer saw it (``[n]``); :class:`PlotOutline` is the plot stage's outline.
* :class:`Script` is the script: scenes with a duration, visuals, narration and the
  numbers of the passages each scene drew on. :func:`citation_problems` checks those
  numbers against the passages actually retrieved for the run, in code.
* :class:`Storyboard` is the storyboard stage's output: a :class:`CharacterBible` (the
  piece's visual style and, per character, a fixed visual description that goes verbatim
  into every image prompt) and a :class:`ShotList` (per shot: id, scene, duration,
  framing, characters present, setting, action, image prompt and the narration heard
  over it). The models write :class:`CharacterBible` and, per scene,
  :class:`SceneShots`; the ids and scene numbers are assigned in code.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
)

__all__ = [
    "ASPECT_RATIOS",
    "FIELD_LABELS",
    "FIELD_ORDER",
    "MAX_BEATS",
    "MAX_BEAT_CHARS",
    "MAX_DURATION_S",
    "MAX_SCENES",
    "MAX_TITLE_CHARS",
    "MAX_VISUALS_CHARS",
    "MIN_DURATION_S",
    "AspectRatio",
    "BibleCharacter",
    "BriefDraft",
    "BriefField",
    "Character",
    "CharacterBible",
    "CharacterDraft",
    "CreativeBrief",
    "FieldProblem",
    "PlotOutline",
    "Scene",
    "SceneShots",
    "Script",
    "Shot",
    "ShotDraft",
    "ShotList",
    "SourcePassage",
    "Storyboard",
    "brief_problems",
    "citation_problems",
    "length_problems",
    "unknown_citations",
]

MIN_DURATION_S = 5
MAX_DURATION_S = 60
"""A short video: 5 seconds to 1 minute (a scope decision: no long videos)."""

AspectRatio = Literal["16:9", "9:16", "1:1"]
ASPECT_RATIOS: tuple[str, ...] = ("16:9", "9:16", "1:1")
"""Landscape, vertical, square: the ratios image / video models commonly support."""

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]

BriefField = Literal[
    "request",
    "audience",
    "tone",
    "style_references",
    "duration_s",
    "aspect_ratio",
    "characters",
    "must_have",
    "must_avoid",
]

FIELD_ORDER: tuple[BriefField, ...] = (
    "request",
    "audience",
    "tone",
    "style_references",
    "duration_s",
    "aspect_ratio",
    "characters",
    "must_have",
    "must_avoid",
)
"""The order problems are reported in (and so the order the interview asks in)."""

FIELD_LABELS: dict[BriefField, str] = {
    "request": "request",
    "audience": "audience",
    "tone": "tone",
    "style_references": "style references",
    "duration_s": "duration (seconds)",
    "aspect_ratio": "aspect ratio",
    "characters": "characters",
    "must_have": "must-haves",
    "must_avoid": "things to avoid",
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Character(_Strict):
    """One character of the video."""

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
    description: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)
    ]
    """Role and look, enough to draw them consistently."""


class CreativeBrief(_Strict):
    """The validated brief every later stage works from."""

    request: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    """What the user asked for, in their own words (the initial request, verbatim)."""
    audience: ShortText
    tone: ShortText
    style_references: list[ShortText] = Field(min_length=1, max_length=10)
    """Visual styles, artists, films or genres to draw on (at least one)."""
    duration_s: int = Field(ge=MIN_DURATION_S, le=MAX_DURATION_S)
    aspect_ratio: AspectRatio
    characters: list[Character] = Field(max_length=10)
    """May be empty when the user says the video has no characters."""
    must_have: list[ShortText] = Field(max_length=20)
    """May be empty ("nothing in particular")."""
    must_avoid: list[ShortText] = Field(max_length=20)
    """May be empty ("nothing in particular")."""


class CharacterDraft(_Strict):
    """A character as the user described it (not yet checked)."""

    name: str
    description: str = ""


class BriefDraft(_Strict):
    """A partial brief. ``None`` means "not provided yet"; an empty list is an explicit
    "none". Values are kept even when invalid, so the check can say what is wrong."""

    request: str | None = None
    audience: str | None = None
    tone: str | None = None
    style_references: list[str] | None = None
    duration_s: int | None = None
    aspect_ratio: str | None = None
    characters: list[CharacterDraft] | None = None
    must_have: list[str] | None = None
    must_avoid: list[str] | None = None

    def to_brief(self) -> CreativeBrief:
        """The validated brief (raises ``pydantic.ValidationError`` if anything is
        missing or invalid; see :func:`brief_problems`)."""
        return CreativeBrief.model_validate(self.model_dump(exclude_none=True))


class FieldProblem(_Strict):
    """Why one field of a draft does not validate yet."""

    field: BriefField
    kind: Literal["missing", "invalid"]
    message: str
    """Human-readable, e.g. ``"duration (seconds): must be at most 60 (got 180)"``."""

    def __str__(self) -> str:
        return self.message


def brief_problems(draft: BriefDraft) -> list[FieldProblem]:
    """What is still missing or invalid in ``draft``: one problem per field (the first
    error found for it), in :data:`FIELD_ORDER`. Empty when the draft validates as a
    :class:`CreativeBrief`."""
    try:
        draft.to_brief()
    except ValidationError as exc:
        errors = exc.errors(include_url=False)
    else:
        return []
    first: dict[str, dict[str, Any]] = {}
    for err in errors:
        first.setdefault(str(err["loc"][0]), dict(err))
    problems: list[FieldProblem] = []
    for name in FIELD_ORDER:
        err = first.get(name)
        if err is None:
            continue
        label = FIELD_LABELS[name]
        if err["type"] == "missing":
            problems.append(FieldProblem(field=name, kind="missing", message=f"{label}: not given"))
        else:
            problems.append(FieldProblem(field=name, kind="invalid", message=_invalid(label, err)))
    return problems


_MESSAGES = {
    "greater_than_equal": "must be at least {ge}",
    "less_than_equal": "must be at most {le}",
    "literal_error": "must be one of {expected}",
    "string_too_short": "must not be empty",
    "string_too_long": "must be at most {max_length} characters",
    "too_short": "must list at least {min_length}",
    "too_long": "allows at most {max_length} items",
}


def _invalid(label: str, err: dict[str, Any]) -> str:
    template = _MESSAGES.get(err["type"])
    text = template.format(**err.get("ctx", {})) if template else err["msg"]
    where = "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in err["loc"][1:])
    got = err.get("input")
    shown = (
        repr(got)
        if isinstance(got, str | int | float) and err["type"] != "string_too_short"
        else None
    )
    return f"{label}{where}: {text}" + (f" (got {shown})" if shown is not None else "")


# =========================================================================== research


class SourcePassage(_Strict):
    """A passage retrieved for a run, as the writer was shown it.

    ``number`` is the passage's ``[n]`` in the research stage's rendered reference block
    (numbered once for the whole stage, so it is stable for every later prompt of the run);
    the rest is the passage's citation (:class:`studio.rag.Citation`) and the text shown."""

    number: int = Field(ge=1)
    chunk_id: str
    source_id: str
    title: str
    author: str | None
    url: str | None
    user_supplied: bool
    """True for the user's own reference material, False for the bundled library."""
    location: str
    """Section and paragraphs, e.g. ``"Lighting, paragraphs 3-4"``."""
    char_start: int
    char_end: int
    """Character span of the chunk in the ingested document."""
    text: str
    """The passage text as shown to the models (trimmed to fit a small context)."""
    query: str
    """The search query that found it."""
    rerank_score: float | None
    """Cross-encoder score (None without a reranker)."""


# =========================================================================== plot
#
# Length limits of model-written text are checked in code, never sent to the model as
# JSON Schema ``maxLength`` / ``maxItems``: Ollama (and other grammar-constrained
# decoders) enforce those while generating, so a long sentence is cut off mid-word
# instead of being rejected, and the cut text then validates. The outline checks its
# limits in Pydantic validators that are not part of the JSON Schema (an over-long answer
# is invalid output, so the adapter's repair retry asks again); the script's limits are
# a code check of the script stage's rubric (:func:`length_problems`), fed back to the
# writer.

MAX_TITLE_CHARS = 80
MAX_BEAT_CHARS = 300
"""Also the logline's limit."""
MAX_BEATS = 8


def _limit_chars(limit: int) -> AfterValidator:
    def check(value: str) -> str:
        if len(value) > limit:
            raise ValueError(f"at most {limit} characters (got {len(value)})")
        return value

    return AfterValidator(check)


Beat = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1), _limit_chars(MAX_BEAT_CHARS)
]


class PlotOutline(_Strict):
    """The story of the short in a few beats, in order (the plot stage's output)."""

    title: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1), _limit_chars(MAX_TITLE_CHARS)
    ]
    logline: Beat
    """The whole story in one or two sentences."""
    beats: list[Beat] = Field(min_length=2)
    """What happens, one short sentence per beat (setup first, ending last); at most
    :data:`MAX_BEATS`."""

    @field_validator("beats")
    @classmethod
    def _at_most_max_beats(cls, v: list[str]) -> list[str]:
        if len(v) > MAX_BEATS:
            raise ValueError(f"at most {MAX_BEATS} beats (got {len(v)})")
        return v


# =========================================================================== script

MAX_SCENES = 8
"""A short of at most 60 seconds: at most eight scenes, so that a draft, the brief, the
outline and the passages fit a 4,096-token model together."""
MAX_VISUALS_CHARS = 300
"""One or two sentences per scene."""

_CITATION_MARKER = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")


class Scene(_Strict):
    """One scene of the script."""

    # Text lengths: :func:`length_problems`, not the schema (see the note at the plot).

    duration_s: int = Field(ge=1, le=60, description="Length of the scene in whole seconds.")
    visuals: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        description="What the viewer sees: setting, action, framing."
    )
    narration: Annotated[str, StringConstraints(strip_whitespace=True)] = Field(
        description="The voice-over spoken during the scene; empty for a silent scene."
    )
    citations: list[Annotated[int, Field(ge=1)]] = Field(
        description="Numbers of the reference passages this scene drew on (e.g. [1, 3]).",
    )


class Script(_Strict):
    """The script of the short (the script stage's output, approved by a human)."""

    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    scenes: list[Scene] = Field(min_length=1)

    @property
    def total_duration_s(self) -> int:
        return sum(s.duration_s for s in self.scenes)

    def cited(self) -> list[int]:
        """Every passage number the script cites, ascending."""
        return sorted({n for s in self.scenes for n in s.citations})


def length_problems(script: Script) -> list[str]:
    """Text and scene counts over their limits: a title over :data:`MAX_TITLE_CHARS`
    characters, more than :data:`MAX_SCENES` scenes, visuals over
    :data:`MAX_VISUALS_CHARS` characters."""
    problems: list[str] = []
    if len(script.title) > MAX_TITLE_CHARS:
        problems.append(f"the title has {len(script.title)} characters; at most {MAX_TITLE_CHARS}")
    if len(script.scenes) > MAX_SCENES:
        problems.append(
            f"the script has {len(script.scenes)} scenes; at most {MAX_SCENES}: merge some"
        )
    for index, scene in enumerate(script.scenes, start=1):
        if len(scene.visuals) > MAX_VISUALS_CHARS:
            problems.append(
                f"scene {index}: the visuals have {len(scene.visuals)} characters; at most "
                f"{MAX_VISUALS_CHARS} (one or two complete sentences)"
            )
    return problems


def unknown_citations(script: Script, passages: Sequence[SourcePassage]) -> list[int]:
    """Cited numbers that are not passages retrieved for the run (should be empty)."""
    known = {p.number for p in passages}
    return [n for n in script.cited() if n not in known]


def citation_problems(script: Script, passages: Sequence[SourcePassage]) -> list[str]:
    """What is wrong with the script's citations, checked in code against ``passages``
    (the passages retrieved for this run): a citation of a passage that was not
    retrieved, no citation at all although passages were retrieved, or a ``[n]`` marker
    in a scene's text (narration is spoken, so citations go in ``citations``)."""
    known = sorted(p.number for p in passages)
    shown = ", ".join(f"[{n}]" for n in known) or "none"
    problems: list[str] = []
    marked: list[str] = []
    for index, scene in enumerate(script.scenes, start=1):
        wrong = [n for n in scene.citations if n not in known]
        if wrong:
            problems.append(
                f"scene {index} cites {', '.join(f'[{n}]' for n in wrong)}, but the "
                f"retrieved passages are {shown}"
            )
        if _CITATION_MARKER.search(scene.narration) or _CITATION_MARKER.search(scene.visuals):
            marked.append(str(index))
    if marked:
        problems.append(
            f"scene{'s' if len(marked) > 1 else ''} {', '.join(marked)}: delete every "
            '"[n]" marker from the narration and visuals text; passage numbers go only in '
            'the "citations" list'
        )
    if known and not script.cited():
        problems.append(
            f"the script cites no passage: list in each scene's citations the passages "
            f"({shown}) it drew on"
        )
    return problems


# =========================================================================== storyboard
#
# As for the script: no text limits in the JSON Schema the models see; the storyboard
# stage checks lengths in code and feeds them back (``studio.stages.storyboard``).

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class BibleCharacter(_Strict):
    """One character as every shot draws them."""

    name: Text = Field(description="The character's name, exactly as the script uses it.")
    role: Text = Field(description="Who they are in the story, in a few words.")
    look: Text = Field(
        description=(
            "Fixed visual description, used word for word in every image prompt: species or "
            "age, build, face or hair, clothing and colours. Appearance only."
        )
    )


class CharacterBible(_Strict):
    """The fixed look of the piece: its visual style and its characters."""

    style: Text = Field(
        description=(
            "The visual style of the whole piece in one sentence (medium, palette, "
            "lighting), used word for word in every image prompt."
        )
    )
    characters: list[BibleCharacter] = Field(
        description="Every character who appears on screen; empty if there are none."
    )

    def names(self) -> list[str]:
        return [c.name for c in self.characters]

    def find(self, name: str) -> BibleCharacter | None:
        """The character named ``name`` (case and surrounding spaces ignored)."""
        key = name.strip().casefold()
        return next((c for c in self.characters if c.name.casefold() == key), None)


class ShotDraft(_Strict):
    """One shot as a scene's shot writer drafts it (no id, no scene number)."""

    duration_s: int = Field(ge=1, le=60, description="Length of the shot in whole seconds.")
    framing: Text = Field(
        description=(
            'Only the shot size, angle and camera move, in a few words, e.g. "wide shot, '
            'high angle, slow push-in".'
        )
    )
    characters: list[str] = Field(
        description="Names (from the character bible) of the characters on screen; [] if none."
    )
    setting: Text = Field(description="Where the shot takes place and when.")
    action: Text = Field(description="What happens in the shot, in one sentence.")
    image_prompt: Text = Field(
        description=(
            "A prompt for an image model to draw this shot's keyframe: subject, composition, "
            "setting, light. Refer to characters by name; their look is added from the bible."
        )
    )
    narration: str = Field(
        description=(
            "The words of the scene's narration heard during this shot, copied word for "
            "word; empty if none."
        )
    )


class SceneShots(_Strict):
    """A shot writer's answer for one scene."""

    shots: list[ShotDraft] = Field(min_length=1, description="The scene's shots, in order.")


class Shot(_Strict):
    """One shot of the storyboard: a :class:`ShotDraft` placed by the merge."""

    id: str
    """Stable within a storyboard: ``sc<scene>-sh<n>``, e.g. ``sc02-sh01``."""
    scene: int = Field(ge=1)
    """The script scene (1-based) the shot belongs to."""
    duration_s: int = Field(ge=1, le=60)
    framing: str
    characters: list[str]
    setting: str
    action: str
    image_prompt: str
    narration: str
    """The part of scene ``scene``'s narration heard over this shot."""


class ShotList(_Strict):
    shots: list[Shot] = Field(min_length=1)

    @property
    def total_duration_s(self) -> int:
        return sum(s.duration_s for s in self.shots)

    def of_scene(self, scene: int) -> list[Shot]:
        return [s for s in self.shots if s.scene == scene]


class Storyboard(_Strict):
    """The storyboard: the character bible and the shot list, in scene order."""

    bible: CharacterBible
    shot_list: ShotList

    @property
    def shots(self) -> list[Shot]:
        return self.shot_list.shots
