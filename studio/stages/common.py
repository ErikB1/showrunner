"""What the research, plot, script and storyboard stages share: the brief from the pipeline
state, the JSON state channels every stage reads, the accounting of model calls, the
resume value of an approval gate, and the literal word matching of must-have / must-avoid
checks.

State keys every later stage reads (the pipeline's channels, JSON values):

``run_id``            the run id (labels every model request; a new id when absent)
``interview_result``  :class:`~studio.stages.interview.InterviewResult` as JSON; its
                      ``brief`` must be set (outcome ``complete``), else the stage raises
                      :class:`BriefMissingError`
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints, model_validator

from kit.agents import AgentResult
from kit.llm.adapters.base import ChatModel
from kit.llm.types import Usage
from kit.prompts import RenderedPrompt
from kit.runtime import ApprovalDecided, EventEmitter, EventSink
from studio.schemas import CreativeBrief
from studio.stages.interview import InterviewResult, PromptRef

__all__ = [
    "LARGE_WINDOW_MAX_OUTPUT_TOKENS",
    "SMALL_CONTEXT_WINDOW",
    "ApprovalDecision",
    "ApproveOnly",
    "BriefMissingError",
    "StageInputError",
    "Tally",
    "brief_from_state",
    "emit_gate_decision",
    "output_cap",
    "prompt_ref",
    "stage_input",
    "stems",
    "words",
]


class StageInputError(RuntimeError):
    """A channel a stage reads is missing from the pipeline state (an earlier stage has
    not run)."""


class BriefMissingError(StageInputError):
    """The pipeline state has no validated brief (the interview is missing or incomplete)."""


def stage_input[M: BaseModel](state: Mapping[str, Any], key: str, model: type[M]) -> M:
    """The earlier stage's result in channel ``key``, validated as ``model``."""
    raw = state.get(key)
    if not raw:
        raise StageInputError(f"no {key} in the state: run that stage first")
    return model.model_validate(raw)


def brief_from_state(state: Mapping[str, Any]) -> CreativeBrief:
    """The validated brief of ``interview_result`` (see the module docstring)."""
    raw = state.get("interview_result")
    if not raw:
        raise BriefMissingError("no interview_result in the state: run the interview first")
    result = InterviewResult.model_validate(raw)
    if result.brief is None:
        missing = ", ".join(str(p) for p in result.missing)
        raise BriefMissingError(f"the interview is incomplete (missing: {missing})")
    return result.brief


SMALL_CONTEXT_WINDOW = 32_768
"""A model whose context window is at most this many tokens keeps each stage call's own
output cap: there the cap shares the window with the prompt (qwen3:8b on Ollama: 4,096)."""

LARGE_WINDOW_MAX_OUTPUT_TOKENS = 8_192
"""The output cap of a stage call on a model with a larger window."""


def output_cap(model: ChatModel, small_window_cap: int) -> int:
    """The ``max_output_tokens`` of a stage call: ``small_window_cap`` on a model whose
    context window is at most :data:`SMALL_CONTEXT_WINDOW`, else
    :data:`LARGE_WINDOW_MAX_OUTPUT_TOKENS` (at most the model's maximum output).

    The stage caps are sized for qwen3:8b with reasoning off. A hosted model needs more:
    reasoning or thinking tokens count against the cap, and tokenizers differ. Measured on
    one recorded script case (2026-12-10, cap 4,000): at its default effort gpt-6-luna
    spent 126 / 269 / 893 output tokens on reasoning in the plot, writer and critic calls,
    and Claude Haiku 5.5 0 / 783 / 1,347 on thinking; with thinking off, Haiku's critic
    answer alone was 831 tokens (cap 800), its tokenizer counting about 1.5-1.8 times the
    tokens of the other two for the same JSON. Gemini 3.5 Flash-Lite (minimal thinking)
    used at most 255. A route's cap follows its first model's window. The research agent
    uses this for its reasoning-off cap and the model's default with reasoning on
    (:func:`studio.stages.research_agent.research_agent`)."""
    caps = model.capabilities
    if caps.context_window <= SMALL_CONTEXT_WINDOW:
        return small_window_cap
    return min(LARGE_WINDOW_MAX_OUTPUT_TOKENS, caps.max_output_tokens)


def prompt_ref(prompt: RenderedPrompt) -> PromptRef:
    """The identity of a rendered prompt, as the stages record it."""
    return PromptRef.model_validate(prompt.model_dump(exclude={"text"}))


class Tally(BaseModel):
    """Summed token usage, the number of model calls (agent runs, one structured answer
    each) and the prompts used, as a stage records them; dollars come from the ledger by
    the labels on each request."""

    model_config = ConfigDict(extra="forbid")

    usage: Usage = Usage()
    model_calls: int = 0
    prompts: list[PromptRef] = []

    def add(self, result: AgentResult, *prompts: PromptRef) -> None:
        """Count one agent run (completed or not: a stopped call was still paid)."""
        self.usage = self.usage + result.usage
        self.model_calls += 1
        self.note(*prompts)

    def note(self, *prompts: PromptRef) -> None:
        for ref in prompts:
            if ref not in self.prompts:
                self.prompts.append(ref)


# =========================================================================== approval gates

Notes = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class ApprovalDecision(BaseModel):
    """The resume value of an approval gate: ``{"decision": "approve"}`` or
    ``{"decision": "revise", "notes": "..."}`` (notes required for ``revise``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: Literal["approve", "revise"]
    notes: Notes | None = None
    """Required for ``revise``: what to change."""

    @model_validator(mode="after")
    def _revise_needs_notes(self) -> ApprovalDecision:
        if self.decision == "revise" and self.notes is None:
            raise ValueError("a revise decision needs notes saying what to change")
        return self


class ApproveOnly(BaseModel):
    """The resume value once no revision is left."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    decision: Literal["approve"]
    notes: Notes | None = None


def emit_gate_decision(
    sinks: Sequence[EventSink],
    *,
    run_id: str,
    stage: str,
    gate: str,
    version: int,
    decision: str,
) -> None:
    """Record the human's answer at an approval gate as an
    :class:`~kit.runtime.ApprovalDecided` event (``decisions``: one ``{"gate", "decision",
    "version"}``), emitted by the review node right after its ``interrupt()`` returned
    the answer, so the event log holds the decision actually taken at the pause (the
    trajectory checks read it: :mod:`evals.trajectory`). ``sinks``: event sinks only
    (the run's event log), not the tracer, whose approval spans are per tool call.

    A review node that is re-run after a crash emits again, with the same event key
    (invocation ``<stage>:<run>:<gate>:v<version>``, seq 0)."""
    if not sinks:
        return
    invocation = f"{stage}:{run_id}:{gate}:v{version}"
    envelope = {
        "run_id": run_id,
        "invocation_id": invocation,
        "root_invocation_id": invocation,
        "agent": stage,
        "stage": stage,
    }
    EventEmitter(envelope=envelope, seq=0, sinks=sinks).emit(
        ApprovalDecided,
        span_id=invocation,
        parent_span_id=None,
        turn=0,
        decisions=[{"gate": gate, "decision": decision, "version": version}],
    )


# =========================================================================== word matching

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "any", "are", "as", "at", "be", "by", "for", "from", "in", "into",
        "is", "it", "its", "no", "not", "of", "on", "or", "the", "their", "this", "to",
        "with", "without",
    }
)  # fmt: skip
_SUFFIXES = ("ies", "es", "s", "ing", "ed", "y", "e")


def words(text: str) -> list[str]:
    """The words of ``text``, lower-cased (letters, digits, an apostrophe suffix; a
    typographic apostrophe counts as ``'``)."""
    return _WORD.findall(text.lower().replace("\u2019", "'").replace("\u2018", "'"))


def _stem(word: str) -> str:
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def stems(text: str) -> set[str]:
    """The stems of ``text``'s words minus a few stop words (common suffixes stripped, so
    "snowy forest" and "snow" / "forests" share stems). Literal: see the script stage's
    docstring for how such a check passes and fails wrongly."""
    return {_stem(w) for w in words(text) if w not in _STOPWORDS}
