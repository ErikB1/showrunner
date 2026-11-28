"""Opt-in live checks of the OpenAI-compatible adapter against a local Ollama (qwen3:8b).

Skipped unless ``SHOWRUNNER_LIVE_OLLAMA=1``; the default ``pytest`` run stays offline.
When enabled, this module overrides the test-wide network guard (``_block_network`` in
``tests/conftest.py``) for its own tests only, so nothing else gains network access.

    SHOWRUNNER_LIVE_OLLAMA=1 uv run pytest tests/live/test_ollama_live.py -v -s

Small local models are non-deterministic: each behavioural check retries a few times
and reports how many attempts it needed (printed with ``-s``).
"""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Awaitable, Callable
from typing import Any

import openai
import pytest

from kit.llm.adapters.openai_compat import OpenAICompatAdapter, local_model_capabilities
from kit.llm.errors import (
    ContextLengthError,
    LLMConnectionError,
    UnsupportedCapability,
    UnusableAnswerError,
)
from kit.llm.streaming import BlockStart, MessageEnd, ReasoningDelta, TextDelta
from kit.llm.types import (
    Message,
    Request,
    Response,
    StopReason,
    ToolChoice,
    ToolResultBlock,
    ToolSpec,
)
from tests.contract.scenarios import (
    RED_SQUARE,
    WeatherReport,
    cache_request,
    follow_up,
    parallel_turn1_request,
    reasoning_turn1_request,
    structured_request,
    text_basic_request,
    tool_results_for,
    tool_turn1_request,
)

LIVE = os.environ.get("SHOWRUNNER_LIVE_OLLAMA") == "1"
BASE_URL = os.environ.get("SHOWRUNNER_OLLAMA_URL", "http://127.0.0.1:11434/v1")
MODEL = os.environ.get("SHOWRUNNER_OLLAMA_MODEL", "qwen3:8b")
ATTEMPTS = 4

pytestmark = pytest.mark.skipif(not LIVE, reason="set SHOWRUNNER_LIVE_OLLAMA=1 to run")


@pytest.fixture(autouse=True)
def _block_network() -> None:
    """Overrides the suite-wide guard for this module only (it is skipped unless opted in)."""


def adapter(base_url: str = BASE_URL) -> OpenAICompatAdapter:
    return OpenAICompatAdapter.for_ollama(MODEL, base_url=base_url)


async def until(what: str, attempt: Callable[[], Awaitable[Any]], ok: Callable[[Any], bool]) -> Any:
    """Run ``attempt`` until ``ok`` holds (small models misbehave sometimes). An unusable
    answer (e.g. thinking used the whole output budget → ``TruncatedError``) counts as a
    failed attempt, as it would for a caller that retries."""
    last: Any = None
    for n in range(1, ATTEMPTS + 1):
        try:
            last = await attempt()
        except UnusableAnswerError as exc:
            last = exc
            print(f"\n[live] {what}: attempt {n} raised {type(exc).__name__}: {exc}")
            continue
        if ok(last):
            print(f"\n[live] {what}: ok after {n} attempt(s)")
            return last
        print(f"\n[live] {what}: attempt {n} did not show the behaviour: {_short(last)}")
    pytest.fail(f"{what}: not observed in {ATTEMPTS} attempts; last: {_short(last)}")


def _short(value: Any) -> str:
    if isinstance(value, Response):
        return (
            f"stop={value.stop_reason} text={value.text[:80]!r} "
            f"calls={[(c.name, c.arguments) for c in value.tool_calls]}"
        )
    return repr(value)[:200]


async def test_text() -> None:
    r = await until(
        "text",
        lambda: adapter().complete(text_basic_request()),
        lambda r: r.stop_reason is StopReason.END_TURN and "pong" in r.text.lower(),
    )
    assert r.usage.input_tokens + r.usage.cache_read_tokens > 0
    assert r.message.reasoning, "qwen3 thinks by default"


async def test_effort_none_turns_thinking_off() -> None:
    r = await until(
        "answer with thinking off",
        lambda: adapter().complete(text_basic_request().model_copy(update={"effort": "none"})),
        lambda r: "pong" in r.text.lower(),
    )
    assert r.message.reasoning == []


async def test_tool_round_trip_with_reasoning_replay() -> None:
    m = adapter()
    # The canonical request reserves 4096 output tokens, the server's whole default
    # context, which the adapter refuses (prompt-floor guard); use a realistic budget.
    req = reasoning_turn1_request().model_copy(update={"max_output_tokens": 1024})
    r1 = await until(
        "tool call (effort=medium)",
        lambda: m.complete(req),
        lambda r: [c.name for c in r.tool_calls] == ["get_weather"],
    )
    assert r1.message.reasoning, "expected thinking with effort=medium"
    turn2 = follow_up(req, r1)
    r2 = await until(
        "answer after the tool result",
        lambda: m.complete(turn2),
        lambda r: r.stop_reason is StopReason.END_TURN and "18" in r.text,
    )
    assert r2.tool_calls == []
    # The replayed reasoning really reaches the model: the same turn-2 request without
    # the reasoning block has a smaller prompt (qwen3 renders reasoning inside the
    # current tool loop).
    bare = r1.message.model_copy(
        update={"content": [b for b in r1.message.content if b.type != "reasoning"]}
    )
    without = turn2.model_copy(
        update={"messages": [*req.messages, bare, turn2.messages[-1]], "max_output_tokens": 8}
    )
    with_reasoning = turn2.model_copy(update={"max_output_tokens": 8})

    def prompt(r: Response) -> int:
        return r.usage.input_tokens + r.usage.cache_read_tokens

    a, b = prompt(await m.complete(with_reasoning)), prompt(await m.complete(without))
    print(f"\n[live] turn-2 prompt_tokens with replayed reasoning {a}, without {b}")
    assert a > b


async def test_parallel_tools() -> None:
    def two_cities(r: Response) -> bool:
        cities = sorted(str(c.arguments.get("city", "")).lower() for c in r.tool_calls)
        return len(cities) == 2 and "paris" in cities[0] and "tokyo" in cities[1]

    m = adapter()
    req = parallel_turn1_request()
    r1 = await until("two tool calls in one turn", lambda: m.complete(req), two_cities)
    r2 = await until(
        "answer using both results",
        lambda: m.complete(follow_up(req, r1)),
        lambda r: "18" in r.text and "25" in r.text,
    )
    assert r2.stop_reason is StopReason.END_TURN


async def test_tool_error_result() -> None:
    m = adapter()
    req = tool_turn1_request()
    r1 = await until("tool call", lambda: m.complete(req), lambda r: bool(r.tool_calls))
    failed = Message.tool(
        *(ToolResultBlock.of(c, "service down", is_error=True) for c in r1.tool_calls)
    )
    follow = req.model_copy(update={"messages": [*req.messages, r1.message, failed]})
    r2 = await until(
        "answer after a failed tool",
        lambda: m.complete(follow),
        lambda r: r.stop_reason is StopReason.END_TURN and bool(r.text),
    )
    assert r2.tool_calls == []


async def test_structured_output() -> None:
    r = await until(
        "structured output",
        lambda: adapter().complete(structured_request()),
        lambda r: isinstance(r.parsed, WeatherReport) and r.parsed.temp_c == 18,
    )
    assert r.parsed.city.lower().startswith("paris")


async def test_streaming_text_and_tools() -> None:
    m = adapter()

    async def streamed_text() -> list[Any]:
        return [e async for e in m.stream(text_basic_request())]

    events = await until(
        "streamed text",
        streamed_text,
        lambda evs: isinstance(evs[-1], MessageEnd) and "pong" in evs[-1].response.text.lower(),
    )
    assert any(isinstance(e, ReasoningDelta) for e in events)
    deltas = "".join(e.text for e in events if isinstance(e, TextDelta))
    assert deltas == events[-1].response.text

    async def streamed_tools() -> Response:
        evs = [e async for e in m.stream(tool_turn1_request())]
        assert any(isinstance(e, BlockStart) and e.kind == "tool_call" for e in evs)
        end = evs[-1]
        assert isinstance(end, MessageEnd)
        return end.response

    r = await until("streamed tool call", streamed_tools, lambda r: bool(r.tool_calls))
    assert r.stop_reason is StopReason.TOOL_USE
    assert r.usage.output_tokens > 0


async def test_image_input_is_refused_before_the_call() -> None:
    """qwen3:8b has no vision (/api/show capabilities), so the adapter refuses locally."""
    request = Request(messages=[Message.user(RED_SQUARE, "What color is this square?")])
    with pytest.raises(UnsupportedCapability):
        await adapter().complete(request)


async def test_ollama_rejects_an_image_for_a_text_model() -> None:
    """Evidence for the capability declaration: send an image anyway, bypassing the adapter."""
    client = openai.AsyncOpenAI(api_key="ollama", base_url=BASE_URL, max_retries=0)
    url = f"data:image/png;base64,{RED_SQUARE.data}"
    content = [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "What color is this square? One word."},
    ]
    try:
        with pytest.raises(openai.BadRequestError, match=r"(?i)multimodal") as ei:
            await client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": content}],
                extra_body={"reasoning_effort": "none"},
            )
    finally:
        await client.close()
    print(f"\n[live] image to {MODEL}: HTTP {ei.value.status_code} {ei.value.message}")


async def test_connection_refused_is_a_connection_error() -> None:
    m = adapter(base_url="http://127.0.0.1:9/v1")
    with pytest.raises(LLMConnectionError) as ei:
        await m.complete(text_basic_request())
    assert ei.value.retryable
    with pytest.raises(LLMConnectionError):
        async for _ in m.stream(text_basic_request()):
            pass


async def test_tool_choice_none_without_history_answers_in_text() -> None:
    """The emulation (tools omitted) is used only without tool history; it must give text."""
    req = tool_turn1_request().model_copy(update={"tool_choice": ToolChoice.none()})
    r = await until(
        "text answer under tool_choice=none",
        lambda: adapter().complete(req),
        lambda r: r.stop_reason is StopReason.END_TURN and bool(r.text),
    )
    assert r.tool_calls == []
    assert '"name"' not in r.text, f"imitated tool call: {r.text!r}"


async def test_tool_choice_none_with_tool_history_is_refused() -> None:
    m = adapter()
    req = tool_turn1_request()
    r1 = await until("tool call", lambda: m.complete(req), lambda r: bool(r.tool_calls))
    history = [*req.messages, r1.message, tool_results_for(r1), Message.user("Now Tokyo?")]
    later = req.model_copy(update={"messages": history, "tool_choice": ToolChoice.none()})
    with pytest.raises(UnsupportedCapability) as ei:
        await m.complete(later)
    assert ei.value.capability == "tool_choice.none+tool_history"


async def test_silent_truncation_is_caught() -> None:
    """(a) the canonical cache request cannot fit 4096 tokens: refused before the call;
    (b) declaring a larger window than the server runs makes Ollama truncate silently,
    which the adapter detects from the reported prompt_tokens."""
    with pytest.raises(ContextLengthError, match="lower bound"):
        await adapter().complete(cache_request())
    too_big = local_model_capabilities(
        context_window=32768, thinking=True, can_disable_thinking=True
    )
    lying = OpenAICompatAdapter.for_ollama(MODEL, base_url=BASE_URL, capabilities=too_big)
    records: list[Any] = []
    lying.add_usage_hook(records.append)
    with pytest.raises(ContextLengthError, match="truncated silently") as ei:
        await lying.complete(cache_request().model_copy(update={"effort": "none"}))
    print(f"\n[live] truncation detected: {ei.value}")
    assert [r.partial for r in records] == [True]


async def test_multi_turn_chat_with_default_thinking() -> None:
    """Review 2 BLOCKER 1: turns 2 and 3 of a chat used to raise a false "truncated
    silently" because the floor counted earlier turns' reasoning, which qwen3 drops."""
    m = adapter()
    history = [Message.user("Name one planet of the solar system.")]
    system = "You are a concise assistant. Answer in one short sentence."
    prompts: list[int] = []
    for turn, follow in enumerate(("Name another one.", "And one more, please.", None)):
        r = await until(
            f"turn {turn + 1}",
            lambda h=history: m.complete(Request(system=system, messages=h)),
            lambda r: r.stop_reason is StopReason.END_TURN and bool(r.text),
        )
        assert r.message.reasoning, "default thinking is expected on every turn"
        prompts.append(r.usage.input_tokens + r.usage.cache_read_tokens)
        if follow is not None:
            history = [*history, r.message, Message.user(follow)]
    print(f"\n[live] 3-turn chat ok, prompt_tokens per turn {prompts}")


async def test_abandoned_stream_is_closed() -> None:
    """Review 2 MAJOR 3: an abandoned stream must close its response so Ollama stops
    generating; before the fix the next call waited ~57 s."""
    m = adapter()
    long = Request(
        messages=[Message.user("Write the numbers from 1 to 600 in words, comma separated.")],
        effort="none",
        max_output_tokens=2500,
    )
    short = Request(messages=[Message.user("Say ok.")], effort="none", max_output_tokens=5)
    async with contextlib.aclosing(m.stream(long)) as events:
        async for event in events:
            if isinstance(event, TextDelta):
                break
    started = time.perf_counter()
    await m.complete(short)
    elapsed = time.perf_counter() - started
    print(f"\n[live] call right after an abandoned stream: {elapsed:.2f}s")
    assert elapsed < 10


async def test_swallowed_tool_call_is_never_an_empty_final_answer() -> None:
    """Review 2 MINOR 5: Ollama drops a malformed tool call and returns an empty stop;
    the adapter must raise a retryable UnusableAnswerError, never return it as final."""
    write = ToolSpec(
        name="write_file",
        description="Write a file.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        },
    )
    prompt = (
        "Use write_file to save a Python file x.py whose content is exactly: "
        'print("a \\"quoted\\" \\\\ backslash")\nprint(\'{"json": [1,2]}\')'
    )
    request = Request(
        messages=[Message.user(prompt)], tools=[write], effort="none", max_output_tokens=800
    )
    outcomes = []
    for _ in range(3):
        try:
            r = await adapter().complete(request)
        except UnusableAnswerError as exc:
            outcomes.append(f"swallowed call → UnusableAnswerError(retryable={exc.retryable})")
            continue
        assert r.tool_calls or r.text, "an empty final answer must not be returned"
        outcomes.append(f"{r.stop_reason.value} with {len(r.tool_calls)} call(s)")
    assert all("retryable=False" not in o for o in outcomes), outcomes
    print(f"\n[live] malformed-call prompt: {outcomes}")
