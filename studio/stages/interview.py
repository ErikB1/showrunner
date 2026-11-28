"""Interview stage: turn a user's request into a validated :class:`~studio.schemas.CreativeBrief`.

The user describes a short video; the stage fills what it can from that request and asks
for the rest, one focused question at a time, through LangGraph ``interrupt()``, until the
deterministic check (:func:`~studio.schemas.brief_problems`) reports nothing missing or a
question cap is reached.

Who decides what
----------------
The path is known, so it is a fixed workflow; the model is used only where free text has
to be understood or written.

==================================  ===========================================================
code (deterministic)                model (one structured-output call each)
==================================  ===========================================================
what is missing or invalid          extract brief fields from the request / the latest answer
(Pydantic validation of the draft)  (normalising, e.g. "vertical" → ``"9:16"``)
which field to ask next (the first  word the question for the field code picked (with the
problem in ``FIELD_ORDER``)         reason, when an earlier answer was invalid)
whether to ask at all, when to      notice "you decide" / "no preference" for the field just
stop, the question cap              asked; then, in a separate call, propose a default for it
                                    (code records it as defaulted)
which extracted values to accept:
the asked field as read; any other
field only if the user's message
backs it (:func:`backed`: most of
each item's words occur in the
message, items kept one by one; a
number; an orientation word); an
empty list or "you decide" only for
the asked field
the transcript, accounting
==================================  ===========================================================

So the model can never ask about a field the user already gave validly (code picks the
field), never stop early or ask forever (code routes), and every prompt it
gets is small and of fixed shape (the request, or the last question and answer; the brief
so far only for a default proposal), which keeps a small local model's 4,096-token context
safe however long the interview runs. The answer prompt does not show the brief so far: a
small model shown it echoed the brief back and left the asked field empty.

What the word check does and does not guarantee: a field nobody asked about is kept only
where the user's own words carry it (at least 80% of each item's content words, prompt
words excluded), which stops copied field descriptions and padded, made-up list items. It
is a lexical check, not understanding: a value assembled from the user's own words can
still pass (for a character, only the name is checked; "the fox" from "a video about a
fox"), and a correct paraphrase can fail ("children" for "kids"), which costs one
question. The asked field and a delegated default are the model's reading, not checked.

Why not a tool-calling agent loop with an ``ask_user`` tool: the model would decide when to
ask and when to stop, its context would grow with every question, and the partial brief
would live in the conversation (or a process-local object rebuilt from it) instead of in
an explicit, checkpointed state channel. Here the question is asked by the ``ask`` node.

Graph
-----
::

    START → begin → extract ─┬─ nothing missing, or cap reached → finish → END
                       ↑     ├─ the answer left the field to us → propose ─┐ (same choice)
                       ↑     └─ else → phrase → ask ┐
                       └────────────────────────────┘

``begin``    puts the request into an empty draft.
``extract``  model call: :class:`BriefUpdate` from the request (first time) or from the
             last answer; code merges the accepted values into the draft and records
             defaulted fields (when the answer delegates the asked field, the merge waits
             for ``propose``).
``propose``  model call: a default proposal for the delegated field; then the merge.
             (Its own step, so each priced step makes one call: a budget stop never
             discards a call already paid.)
``phrase``   code picks the first problem; model call: the question text.
``ask``      ``interrupt(InterviewQuestion)``; the resume value (a non-empty string,
             validated inside ``interrupt()``, so an empty answer is rejected without
             being recorded) is appended to the transcript. No model call here, so the
             node is safe to re-run on resume.
``finish``   code: the :class:`InterviewResult`, ``complete`` or ``incomplete``.

Every step's result is checkpointed (run with ``durability="sync"``): the draft, the
transcript and the pending question live in the graph state, so a process killed at a
question, or in the middle of a model call, resumes on a rebuilt graph with nothing lost
and nothing asked twice (a model call cut off by the kill runs again).

What a UI / CLI implements
--------------------------
The interrupt value is :class:`InterviewQuestion` as JSON::

    {"type": "interview_question", "field": "duration_s",
     "question": "How long should it be?", "reason": "duration (seconds): must be at most
     60 (got 180)" | null, "number": 3, "max_questions": 10,
     "missing": [{"field": "duration_s", "kind": "invalid", "message": "..."}, ...]}

Show ``question`` (and ``reason`` if set) and resume with the user's answer:

* **Direct use**: :meth:`InterviewStage.resume` ``(thread_id, "45 seconds")``; it refuses
  an answer when no question is pending.
* **Embedded** (:meth:`InterviewStage.as_node` in a pipeline graph): read the question with
  :func:`pending_question` ``(graph, config)`` and resume with the command it builds,
  ``graph.ainvoke(pending.resume("45 seconds"), config)``. ``None`` means no question is
  pending: continue with ``graph.ainvoke(None, config)`` (a step stopped, e.g. a killed
  process or a model error) or the stage is done. Two LangGraph behaviours make the plain
  forms unsafe here, because the parent's checkpoint only advances when the whole
  ``interview`` node finishes: after a step following an answer stops, the parent's
  ``snapshot.interrupts`` still shows the question already answered, and a plain
  ``Command(resume=answer)`` is kept and handed to the *next* question when the run is
  continued with ``ainvoke(None)``. :func:`pending_question` reads the stage's own
  (subgraph) checkpoint, and its command addresses the answer to that question's
  interrupt id, which a later question never shares.

Accounting
----------
Each model call runs with ``RunContext(run_id=..., stage="interview",
labels=prompt.labels())``, so every request's metadata (and so the cost ledger) carries
the run id, ``stage: interview`` and the prompt's name and version. The result sums the
calls' token usage and lists the prompt identities used; dollars come from the ledger by
those labels.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict, cast

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, StateSnapshot, interrupt
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from kit.agents import Agent
from kit.llm.adapters.base import ChatModel
from kit.llm.types import Effort, Usage
from kit.prompts import FilePromptSource, PromptSource, RenderedPrompt
from kit.runtime import Budget, EventSink, RunContext, new_id
from studio.budgets import RunBudgets
from studio.schemas import (
    FIELD_ORDER,
    BriefDraft,
    BriefField,
    CharacterDraft,
    CreativeBrief,
    FieldProblem,
    brief_problems,
)

__all__ = [
    "DEFAULT_MAX_QUESTIONS",
    "DEFAULT_PROMPT",
    "EXTRACT_PROMPT",
    "PROMPT_DIR",
    "QUESTION_INTERRUPT_TYPE",
    "QUESTION_PROMPT",
    "STAGE",
    "Answer",
    "BriefUpdate",
    "InterviewError",
    "InterviewInput",
    "InterviewOutput",
    "InterviewQuestion",
    "InterviewResult",
    "InterviewStage",
    "InterviewState",
    "InterviewStateError",
    "InterviewStep",
    "PendingQuestion",
    "PhrasedQuestion",
    "PromptRef",
    "QuestionAnswer",
    "apply_update",
    "backed",
    "content_words",
    "pending_question",
    "supported",
]

STAGE = "interview"
PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
EXTRACT_PROMPT = "interview/extract"
QUESTION_PROMPT = "interview/question"
DEFAULT_PROMPT = "interview/default"
FIELDS_PROMPT = "interview/fields"
QUESTION_INTERRUPT_TYPE = "interview_question"
DEFAULT_MAX_QUESTIONS = 10
"""Eight askable fields, plus room for two re-asks."""

_CALL_BUDGET = Budget(max_turns=1, max_seconds=300)
"""Each model call is one structured answer: one turn (the adapter's repair retry for
invalid output is not a turn)."""

AskableField = Literal[
    "audience",
    "tone",
    "style_references",
    "duration_s",
    "aspect_ratio",
    "characters",
    "must_have",
    "must_avoid",
]
_ASKABLE: tuple[AskableField, ...] = (
    "audience",
    "tone",
    "style_references",
    "duration_s",
    "aspect_ratio",
    "characters",
    "must_have",
    "must_avoid",
)

Answer = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
"""The resume value of a question: the user's answer, non-empty."""


# =========================================================================== model I/O


class BriefUpdate(BaseModel):
    """What the extraction call returns: the fields one message gives (``None``: not
    given). ``client_leaves_it_to_you``: the answer delegates the field just asked ("you
    decide"); it is ignored for the initial request. Also the output of the default
    proposal call (only the delegated field is read)."""

    model_config = ConfigDict(extra="ignore")

    audience: str | None = None
    tone: str | None = None
    style_references: list[str] | None = None
    duration_s: int | None = None
    aspect_ratio: str | None = None
    characters: list[CharacterDraft] | None = None
    must_have: list[str] | None = None
    must_avoid: list[str] | None = None
    client_leaves_it_to_you: bool = False


class PhrasedQuestion(BaseModel):
    """What the question call returns."""

    model_config = ConfigDict(extra="ignore")

    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


def apply_update(
    draft: BriefDraft,
    defaulted: Sequence[str],
    update: BriefUpdate,
    asked: BriefField | None = None,
    *,
    said: str = "",
    prompt_words: frozenset[str] = frozenset(),
    proposal: BriefUpdate | None = None,
) -> tuple[BriefDraft, list[BriefField]]:
    """Merge an extraction into the draft. ``asked`` is the field of the question the
    message answers (None for the initial request), ``said`` the message itself,
    ``prompt_words`` the content words of the prompt's field descriptions, ``proposal``
    the default proposed for a delegated ``asked`` field.

    Each accepted field replaces the draft's value (lists as a whole; ``None`` and empty
    strings count as not given). The asked field is the model's reading of the answer;
    when the answer delegates it (``client_leaves_it_to_you``), its value is the
    proposal's and it becomes defaulted. Every other field keeps only what the message
    backs (:func:`backed`: list items and characters one by one; the field counts as given
    if anything is left), so a value the client did not state, or a field description the
    model copied from the prompt, is dropped and the field asked about; an empty list
    ("there are none") and a delegation count only for the asked field. A field the user
    gives themselves stops being defaulted."""
    values: dict[str, Any] = {}
    delegated = asked is not None and update.client_leaves_it_to_you
    for name in _ASKABLE:
        source = proposal if name == asked and delegated else update
        value = getattr(source, name) if source is not None else None
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        if name == asked:
            if not _placeholder(name, value, prompt_words):
                values[name] = value
        elif value != [] and (kept := backed(name, value, said, prompt_words)) is not None:
            values[name] = kept
    given = [name for name in _ASKABLE if name in values]
    data = {
        **draft.model_dump(),
        **BriefUpdate.model_validate(values).model_dump(include=set(given)),
    }
    merged = BriefDraft.model_validate(data)
    now_defaulted: list[BriefField] = [
        name
        for name in FIELD_ORDER
        if (name in given and name == asked and delegated)
        or (name in defaulted and name not in given)
    ]
    return merged, now_defaulted


_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "in", "into",
        "is", "it", "its", "just", "like", "my", "no", "of", "on", "or", "our", "so", "some",
        "that", "the", "their", "them", "this", "to", "very", "with",
    }
)  # fmt: skip
_DURATION_WORDS = frozenset({"second", "sec", "minute", "min"})
_RATIO_WORDS = frozenset(
    {"vertical", "portrait", "landscape", "horizontal", "widescreen", "square"}
)


def content_words(text: str) -> set[str]:
    """Lower-cased word tokens minus stop words and single letters, a plural ``s`` dropped
    from words longer than three letters ("films" → "film")."""
    out: set[str] = set()
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in _STOPWORDS or (len(word) == 1 and not word.isdigit()):
            continue
        out.add(word[:-1] if len(word) > 3 and word.endswith("s") else word)
    return out


def _texts(name: str, value: Any) -> list[str]:
    """The text pieces of a value that must each be backed by the message."""
    if name == "characters":
        return [c.name for c in value]
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)]


def _placeholder(name: str, value: Any, prompt_words: frozenset[str]) -> bool:
    """A text value made only of the prompt's own words (e.g. "who the video is for")."""
    if name in ("duration_s", "aspect_ratio"):
        return False
    return any(not (content_words(t) - prompt_words) for t in _texts(name, value))


BACKED_SHARE = 0.8
"""Share of a text piece's own content words (prompt words excluded) that must occur in
the user's message. Made-up items measured 17-67% (they reuse a word or two of the
request), stated values mostly 100%; 0.8 lets a longer stated value carry one extra word."""


def _backed_text(text: str, words: set[str], prompt_words: frozenset[str]) -> bool:
    own = content_words(text) - prompt_words
    return bool(own) and len(own & words) / len(own) >= BACKED_SHARE


def backed(name: str, value: Any, said: str, prompt_words: frozenset[str]) -> Any:
    """The part of ``value`` that the client's message ``said`` backs, or None if nothing
    is: for ``duration_s`` a number or a duration word in the message; for ``aspect_ratio``
    the ratio or an orientation word; for text, each list item and each character name,
    at least :data:`BACKED_SHARE` of its content words (prompt words excluded) must occur
    in the message. List items and characters are kept or dropped one by one."""
    words = content_words(said)
    if name == "duration_s":
        ok = str(value) in re.findall(r"\d+", said) or bool(words & _DURATION_WORDS)
        return value if ok else None
    if name == "aspect_ratio":
        return value if str(value) in said or bool(words & _RATIO_WORDS) else None
    if name == "characters":
        kept = [c for c in value if _backed_text(c.name, words, prompt_words)]
        return kept or None
    if isinstance(value, list):
        kept = [v for v in value if _backed_text(str(v), words, prompt_words)]
        return kept or None
    return value if _backed_text(str(value), words, prompt_words) else None


def supported(name: str, value: Any, said: str, prompt_words: frozenset[str]) -> bool:
    """Whether the message backs all of ``value`` (see :func:`backed`)."""
    return backed(name, value, said, prompt_words) == value


# =========================================================================== stage I/O


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class InterviewQuestion(_Frozen):
    """The interrupt payload: what a UI / CLI shows (see the module docstring)."""

    type: Literal["interview_question"] = QUESTION_INTERRUPT_TYPE
    field: BriefField
    """The field code chose to ask about."""
    question: str
    """The question as the model worded it."""
    reason: str | None = None
    """Why the field is asked again (the earlier answer was invalid or did not give it)."""
    number: int = Field(ge=1)
    """1-based question number."""
    max_questions: int
    missing: list[FieldProblem]
    """Everything still missing or invalid, this field first."""


class QuestionAnswer(_Frozen):
    """One question asked and the answer given."""

    number: int
    field: BriefField
    question: str
    reason: str | None = None
    answer: str


class PromptRef(_Frozen):
    """The identity of a prompt used by the stage (from :class:`kit.prompts.RenderedPrompt`)."""

    name: str
    source: str
    version: str
    revision: str | None = None


class InterviewResult(_Frozen):
    """What the stage produced. ``complete``: ``brief`` is set and nothing is missing;
    ``incomplete``: the question cap was reached and ``missing`` says what is left."""

    outcome: Literal["complete", "incomplete"]
    brief: CreativeBrief | None
    draft: BriefDraft
    """The partial brief as collected (equal to ``brief`` when complete)."""
    missing: list[FieldProblem]
    transcript: list[QuestionAnswer]
    """Every question asked, in order, with its answer."""
    defaulted: list[BriefField]
    """Fields the user left to us; their values were proposed by the model."""
    run_id: str
    stage: Literal["interview"] = STAGE
    usage: Usage
    """Summed token usage of the stage's model calls (dollars: the ledger, by labels)."""
    model_calls: int
    prompts: list[PromptRef]

    @model_validator(mode="after")
    def _consistent(self) -> InterviewResult:
        complete = self.brief is not None and not self.missing
        if complete != (self.outcome == "complete"):
            raise ValueError("a complete outcome has a brief and nothing missing")
        return self

    @property
    def questions_asked(self) -> int:
        return len(self.transcript)


@dataclass(frozen=True)
class InterviewStep:
    """Where a thread stands: a pending ``question``, a final ``result``, or neither (not
    started, or stopped in the middle of a step, e.g. a killed process: call
    :meth:`InterviewStage.resume` without an answer to continue)."""

    thread_id: str
    question: InterviewQuestion | None = None
    result: InterviewResult | None = None


@dataclass(frozen=True)
class PendingQuestion:
    """A question the stage is paused at, with the id of its interrupt."""

    interrupt_id: str
    question: InterviewQuestion

    def resume(self, answer: str) -> Command[Any]:
        """The command answering exactly this question (addressed by interrupt id)."""
        return Command(resume={self.interrupt_id: answer})


async def pending_question(graph: Any, config: Any) -> PendingQuestion | None:
    """The question an interview is paused at in ``graph`` (the stage's own graph, or a
    pipeline graph that embeds :meth:`InterviewStage.as_node`), read from the stage's own
    checkpoint; ``None`` if none is pending. Use this, not the parent graph's
    ``snapshot.interrupts`` (see the module docstring)."""
    return _pending_in(await graph.aget_state(config, subgraphs=True))


def _pending_in(snapshot: StateSnapshot) -> PendingQuestion | None:
    if "interview_transcript" in (snapshot.values or {}):  # the stage's own state
        for pending in snapshot.interrupts:
            value = pending.value
            if isinstance(value, dict) and value.get("type") == QUESTION_INTERRUPT_TYPE:
                return PendingQuestion(pending.id, InterviewQuestion.model_validate(value))
        return None
    for task in snapshot.tasks:
        if isinstance(task.state, StateSnapshot):
            found = _pending_in(task.state)
            if found is not None:
                return found
    return None


class InterviewStateError(RuntimeError):
    """A call does not fit the thread's state: :meth:`InterviewStage.run` on a thread that
    already has an interview, or an answer when no question is pending."""


class InterviewError(RuntimeError):
    """A model call of the stage ended without a usable answer (refusal, invalid output
    after the repair retry, model error). The thread keeps its last checkpoint;
    :meth:`InterviewStage.resume` retries the step."""


class InterviewInput(TypedDict, total=False):
    """Graph input: the user's request, and the pipeline's run id (else a new one) and
    dollar ceiling (see :mod:`studio.budgets`)."""

    interview_request: str
    run_id: str
    max_dollars: str


class InterviewOutput(TypedDict, total=False):
    """Graph output: :class:`InterviewResult` as JSON."""

    interview_result: dict[str, Any] | None


class InterviewState(InterviewInput, InterviewOutput, total=False):
    """The checkpointed state (JSON values only; prefixed to embed in a pipeline)."""

    interview_draft: dict[str, Any]
    interview_defaulted: list[str]
    interview_transcript: list[dict[str, Any]]
    interview_pending: dict[str, Any] | None
    interview_delegated: dict[str, Any] | None
    """The extraction of an answer that left the field to us, until ``propose`` runs."""
    interview_usage: dict[str, Any]
    interview_calls: int
    interview_prompts: list[dict[str, Any]]


# =========================================================================== the stage


class InterviewStage:
    """The interview stage on ``model``.

    Direct use (tests, CLI): :meth:`run`, then :meth:`resume` with each answer, until the
    step has a ``result``. In a pipeline: ``parent.add_node("interview",
    stage.as_node())`` (the parent's state needs ``interview_request`` and
    ``interview_result``; the parent's checkpointer is used), then
    :func:`pending_question` and :meth:`PendingQuestion.resume` to answer.
    """

    def __init__(
        self,
        model: ChatModel,
        *,
        prompts: PromptSource | None = None,
        max_questions: int = DEFAULT_MAX_QUESTIONS,
        checkpointer: Any = None,
        effort: Effort | None = None,
        sinks: Sequence[EventSink] = (),
        budgets: RunBudgets | None = None,
    ) -> None:
        """``effort``: reasoning effort for the stage's calls (None: the model's default;
        ``"none"`` keeps a thinking local model from spending its small output budget on
        reasoning). ``budgets``: the run's and the stage's ceilings (:mod:`studio.budgets`;
        None: only each call's own)."""
        self.budgets = budgets
        if max_questions < 0:
            raise ValueError("max_questions must be >= 0")
        source = prompts if prompts is not None else FilePromptSource(PROMPT_DIR)
        self.extract_prompt = source.get(EXTRACT_PROMPT)
        self.question_prompt = source.get(QUESTION_PROMPT)
        self.default_prompt = source.get(DEFAULT_PROMPT)
        self.prompt_words = frozenset(content_words(source.get(FIELDS_PROMPT).render().text))
        """Words of the field descriptions: a value made only of these is a copied prompt."""
        self.max_questions = max_questions
        self.extractor = Agent(
            name="interview-extract",
            model=model,
            output_schema=BriefUpdate,
            effort=effort,
            budget=_CALL_BUDGET,
            sinks=sinks,
        )
        self.proposer = Agent(
            name="interview-default",
            model=model,
            output_schema=BriefUpdate,
            effort=effort,
            budget=_CALL_BUDGET,
            sinks=sinks,
        )
        self.asker = Agent(
            name="interview-question",
            model=model,
            output_schema=PhrasedQuestion,
            effort=effort,
            budget=_CALL_BUDGET,
            sinks=sinks,
        )
        self.graph = self.builder().compile(
            checkpointer=checkpointer if checkpointer is not None else InMemorySaver()
        )

    # ------------------------------------------------------------------ graph

    def builder(self) -> StateGraph[Any, Any, Any, Any]:
        g: StateGraph[Any, Any, Any, Any] = StateGraph(
            InterviewState, input_schema=InterviewInput, output_schema=InterviewOutput
        )
        g.add_node("begin", self._begin)
        g.add_node("extract", self._extract)
        g.add_node("phrase", self._phrase)
        g.add_node("ask", self._ask)
        g.add_node("finish", self._finish)
        g.add_edge(START, "begin")
        g.add_edge("begin", "extract")
        g.add_node("propose", self._propose)
        g.add_conditional_edges("extract", self._after_extract, ["propose", "phrase", "finish"])
        g.add_conditional_edges("propose", self._route, ["phrase", "finish"])
        g.add_edge("phrase", "ask")
        g.add_edge("ask", "extract")
        g.add_edge("finish", END)
        return g

    def as_node(self) -> Any:
        """The stage compiled without a checkpointer, to add as a node of a pipeline graph
        (it then checkpoints and interrupts through the parent)."""
        return self.builder().compile()

    # ------------------------------------------------------------------ direct use

    async def run(
        self, request: str, *, thread_id: str | None = None, run_id: str | None = None
    ) -> InterviewStep:
        """Start an interview; returns the first question, or the result if none is needed."""
        if not request.strip():
            raise ValueError("the request is empty")
        tid = thread_id or new_id("interview-")
        existing = await self.graph.aget_state(self._config(tid))
        if "interview_transcript" in (existing.values or {}):
            raise InterviewStateError(
                f"thread {tid!r} already has an interview: use resume() to continue it "
                "(current() shows where it stands), or a new thread_id for a new one"
            )
        payload: InterviewInput = {"interview_request": request}
        if run_id is not None:
            payload["run_id"] = run_id
        await self.graph.ainvoke(payload, self._config(tid), durability="sync")
        return await self.current(tid)

    async def resume(self, thread_id: str, answer: str | None = None) -> InterviewStep:
        """Answer the pending question, or (``answer=None``) continue a thread whose
        process stopped mid-step. Returns the next question or the result. An answer when
        no question is pending raises :class:`InterviewStateError` (it would otherwise be
        kept for whichever question comes next)."""
        config = self._config(thread_id)
        payload: Command[Any] | None = None
        if answer is not None:
            pending = await pending_question(self.graph, config)
            if pending is None:
                raise InterviewStateError(
                    f"thread {thread_id!r} has no pending question; call resume(thread_id) "
                    "without an answer to continue it, or current() to see where it stands"
                )
            payload = pending.resume(answer)
        await self.graph.ainvoke(payload, config, durability="sync")
        return await self.current(thread_id)

    async def current(self, thread_id: str) -> InterviewStep:
        """The thread's pending question or result, read from the checkpoint."""
        snapshot = await self.graph.aget_state(self._config(thread_id))
        pending = _pending_in(snapshot)
        if pending is not None:
            return InterviewStep(thread_id, question=pending.question)
        raw = (snapshot.values or {}).get("interview_result")
        if raw:
            return InterviewStep(thread_id, result=InterviewResult.model_validate(raw))
        return InterviewStep(thread_id)

    @staticmethod
    def _config(thread_id: str) -> Any:
        return {"configurable": {"thread_id": thread_id}}

    # ------------------------------------------------------------------ nodes

    async def _begin(self, state: InterviewState) -> dict[str, Any]:
        request = state.get("interview_request") or ""
        if not request.strip():
            raise ValueError("the request is empty")
        return {
            "run_id": state.get("run_id") or new_id("run-"),
            "interview_draft": BriefDraft(request=request).model_dump(mode="json"),
            "interview_defaulted": [],
            "interview_transcript": [],
            "interview_pending": None,
            "interview_usage": Usage().model_dump(mode="json"),
            "interview_calls": 0,
            "interview_prompts": [],
            "interview_result": None,
        }

    async def _extract(self, state: InterviewState) -> dict[str, Any]:
        draft = _draft(state)
        transcript = _transcript(state)
        last = transcript[-1] if transcript else None
        prompt = self.extract_prompt.render(
            request=draft.request,
            field=last.field if last else None,
            question=last.question if last else None,
            answer=last.answer if last else None,
        )
        update, spent = await self._call(self.extractor, prompt, state)
        assert isinstance(update, BriefUpdate)
        if last is not None and update.client_leaves_it_to_you:
            # The default proposal is its own step (one paid call per step), so a budget
            # stop there never throws away the extraction already paid for.
            return {"interview_delegated": update.model_dump(mode="json"), **spent}
        return {**self._merge(state, update, None), **spent, "interview_delegated": None}

    async def _propose(self, state: InterviewState) -> dict[str, Any]:
        """The client left the field just asked to us: one call proposes a value."""
        draft = _draft(state)
        last = _transcript(state)[-1]
        update = BriefUpdate.model_validate(state.get("interview_delegated"))
        default = self.default_prompt.render(
            request=draft.request, brief=_brief_json(draft), field=last.field
        )
        proposal, spent = await self._call(self.proposer, default, state)
        assert isinstance(proposal, BriefUpdate)
        return {**self._merge(state, update, proposal), **spent, "interview_delegated": None}

    def _merge(
        self, state: InterviewState, update: BriefUpdate, proposal: BriefUpdate | None
    ) -> dict[str, Any]:
        draft = _draft(state)
        transcript = _transcript(state)
        last = transcript[-1] if transcript else None
        merged, defaulted = apply_update(
            draft,
            state.get("interview_defaulted") or [],
            update,
            asked=last.field if last else None,
            said=last.answer if last else draft.request or "",
            prompt_words=self.prompt_words,
            proposal=proposal,
        )
        return {
            "interview_draft": merged.model_dump(mode="json"),
            "interview_defaulted": defaulted,
        }

    def _after_extract(self, state: InterviewState) -> Literal["propose", "phrase", "finish"]:
        return "propose" if state.get("interview_delegated") else self._route(state)

    def _route(self, state: InterviewState) -> Literal["phrase", "finish"]:
        if not brief_problems(_draft(state)):
            return "finish"
        if len(state.get("interview_transcript") or []) >= self.max_questions:
            return "finish"
        return "phrase"

    async def _phrase(self, state: InterviewState) -> dict[str, Any]:
        draft = _draft(state)
        transcript = _transcript(state)
        problems = brief_problems(draft)
        problem = problems[0]
        asked_before = any(qa.field == problem.field for qa in transcript)
        reason = problem.message if problem.kind == "invalid" or asked_before else None
        prompt = self.question_prompt.render(
            request=draft.request, brief=_brief_json(draft), field=problem.field, reason=reason
        )
        phrased, spent = await self._call(self.asker, prompt, state)
        assert isinstance(phrased, PhrasedQuestion)
        pending = InterviewQuestion(
            field=problem.field,
            question=phrased.question,
            reason=reason,
            number=len(transcript) + 1,
            max_questions=self.max_questions,
            missing=problems,
        )
        return {"interview_pending": pending.model_dump(mode="json"), **spent}

    async def _ask(self, state: InterviewState) -> dict[str, Any]:
        pending = InterviewQuestion.model_validate(state.get("interview_pending"))
        # Validated inside interrupt(): an invalid answer is rejected, not recorded.
        schema = cast("type[str]", Answer)  # an Annotated str; the stub wants a type
        answer = interrupt(pending.model_dump(mode="json"), response_schema=schema)
        qa = QuestionAnswer(
            number=pending.number,
            field=pending.field,
            question=pending.question,
            reason=pending.reason,
            answer=answer,
        )
        return {
            "interview_transcript": [
                *(state.get("interview_transcript") or []),
                qa.model_dump(mode="json"),
            ],
            "interview_pending": None,
        }

    async def _finish(self, state: InterviewState) -> dict[str, Any]:
        draft = _draft(state)
        problems = brief_problems(draft)
        brief = None if problems else draft.to_brief()
        result = InterviewResult(
            outcome="incomplete" if brief is None else "complete",
            brief=brief,
            draft=draft,
            missing=problems,
            transcript=_transcript(state),
            defaulted=[d for d in FIELD_ORDER if d in (state.get("interview_defaulted") or [])],
            run_id=state.get("run_id") or "",
            usage=Usage.model_validate(state.get("interview_usage") or {}),
            model_calls=state.get("interview_calls", 0),
            prompts=[PromptRef.model_validate(p) for p in state.get("interview_prompts") or []],
        )
        return {"interview_result": result.model_dump(mode="json")}

    # ------------------------------------------------------------------ model calls

    async def _call(
        self, agent: Agent, prompt: RenderedPrompt, state: Mapping[str, Any]
    ) -> tuple[Any, dict[str, Any]]:
        """One structured-output call, labelled with the run, the stage and the prompt.
        Returns the parsed output and the state update for the accounting channels."""
        scope = self.budgets.scope(state, STAGE) if self.budgets is not None else None
        context = RunContext(
            run_id=state.get("run_id"), stage=STAGE, labels=prompt.labels(), budget_parent=scope
        )
        result = await agent.run(prompt.text, context=context)
        if self.budgets is not None:
            self.budgets.check_stop(result.stop, scope, STAGE)
        if not result.completed or result.output is None:
            raise InterviewError(
                f"{agent.name}: the model call stopped ({result.stop_reason}) without a usable "
                f"answer{f': {result.error}' if result.error else ''}"
            )
        usage = Usage.model_validate(state.get("interview_usage") or {}) + result.usage
        ref = PromptRef.model_validate(prompt.model_dump(exclude={"text"})).model_dump(mode="json")
        refs = list(state.get("interview_prompts") or [])
        return result.output, {
            "interview_usage": usage.model_dump(mode="json"),
            "interview_calls": state.get("interview_calls", 0) + 1,
            "interview_prompts": refs if ref in refs else [*refs, ref],
        }


def _draft(state: InterviewState) -> BriefDraft:
    return BriefDraft.model_validate(state.get("interview_draft") or {})


def _transcript(state: InterviewState) -> list[QuestionAnswer]:
    return [QuestionAnswer.model_validate(q) for q in state.get("interview_transcript") or []]


def _brief_json(draft: BriefDraft) -> str:
    """The draft as compact JSON for a prompt (the request is shown separately)."""
    return draft.model_dump_json(exclude_none=True, exclude={"request"})
