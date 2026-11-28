"""Counting the tokens of a request before it is sent.

:class:`TokenCounter` is the protocol: ``count(request) -> int``. None of the providers
we use has a token counter that works **offline**: Anthropic's ``count_tokens`` and
Gemini's ``countTokens`` are network endpoints (one extra round trip per turn), and the
Qwen tokenizer behind Ollama's ``qwen3:8b`` is not on this machine (Ollama exposes no
tokenize endpoint on its OpenAI-compatible API). So the kit ships one counter,
:class:`CharEstimate`, a character-based estimate, and **corrects** it from the usage the
provider reports: after each call the loop records ``reported input tokens / raw
estimate`` (:func:`observed_ratio`) and multiplies the next raw estimate by it
(:func:`calibrated`). The ratio is part of the agent's checkpointed state, so it survives a
resume. A provider's own counter can be plugged in through the protocol where one exists.

Accuracy on Ollama ``qwen3:8b`` (measured 2026-11-27 with
``tests/live/test_context_live.py``: one 11-call tool run whose tool results are mostly
digits, which Qwen tokenizes about one token per digit): the raw estimate was 42-70% under
the reported prompt tokens (median -65%, 11 of 11 calls); the corrected estimate was
within -9% to +14% from the third call on (9 of 9 calls; median -5% over calls 2-11).
The second call is off by -40%: its ratio comes from the first call, which had no tool
result yet. Calls right after a clearing overestimate by about 13-15% (the ratio was
measured on the uncleared view). On ``ScriptedModel`` (whose reported usage is its own
JSON-size estimate) the corrected estimate is within 1% (median) except on those calls.
It is an estimate, never a bound: the policy's threshold (0.75 of the input budget by
default) is the margin for it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from kit.llm.types import (
    ImageBlock,
    ReasoningBlock,
    Request,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    dumps_json,
)

__all__ = [
    "MAX_RATIO",
    "MIN_RATIO",
    "CharEstimate",
    "TokenCounter",
    "calibrated",
    "observed_ratio",
]

MIN_RATIO = 0.25
MAX_RATIO = 4.0
"""Bounds of the correction factor (a wild reported count, e.g. a host that truncated the
prompt silently, must not make the estimate useless)."""


@runtime_checkable
class TokenCounter(Protocol):
    """Counts (or estimates) the input tokens of a request as the provider would bill it."""

    def count(self, request: Request) -> int: ...


@dataclass(frozen=True)
class CharEstimate:
    """``ceil(characters / chars_per_token)`` over everything the model sees (system
    prompt, tool definitions, output schema, message text, tool-call names and arguments,
    tool results, reasoning text), plus ``per_message`` tokens of chat-template overhead
    per message and ``per_image`` tokens per image."""

    chars_per_token: float = 4.0
    per_message: int = 4
    per_image: int = 512

    def count(self, request: Request) -> int:
        chars = len(request.system or "")
        chars += sum(len(dumps_json(t.model_dump(mode="json"))) for t in request.tools)
        if request.output_schema is not None:
            chars += len(dumps_json(request.output_schema.json_schema))
        images = 0
        for message in request.messages:
            for block in message.content:
                if isinstance(block, TextBlock | ReasoningBlock):
                    chars += len(block.text)
                elif isinstance(block, ToolCallBlock):
                    chars += len(block.name) + len(dumps_json(block.arguments))
                elif isinstance(block, ToolResultBlock):
                    chars += len(block.name or "")
                    for c in block.content:
                        if isinstance(c, TextBlock):
                            chars += len(c.text)
                        else:
                            images += 1
                elif isinstance(block, ImageBlock):
                    images += 1
        overhead = self.per_message * (len(request.messages) + (1 if request.system else 0))
        return math.ceil(chars / self.chars_per_token) + overhead + images * self.per_image


def calibrated(raw: int, ratio: float | None) -> int:
    """The raw estimate corrected by the last observed ratio (unchanged without one)."""
    return raw if ratio is None else math.ceil(raw * ratio)


def observed_ratio(raw: int, reported: int) -> float | None:
    """``reported / raw``, clamped to [MIN_RATIO, MAX_RATIO] (None when either is 0: a
    provider that reports no usage gives nothing to learn from)."""
    if raw <= 0 or reported <= 0:
        return None
    return min(MAX_RATIO, max(MIN_RATIO, reported / raw))
