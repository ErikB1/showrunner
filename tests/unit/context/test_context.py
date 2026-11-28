"""Context management (``kit/context``) and the loop's use of it.

A long tool-using run on ``ScriptedModel`` whose provider rejects requests larger than a
small window: without a policy it stops ``context_length``; with one it clears old tool
results, compacts, and completes. Plus: the pure planning functions, the cache-stable
prefix, a compaction surviving a kill (not redone, not re-billed), the token count's
correction from reported usage, and expired artifact references in the model view.
"""

from __future__ import annotations

import itertools
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from kit.agents import Agent, AgentApp, StopReason
from kit.context import (
    COMPACTION_PURPOSE,
    DEFAULT_SUMMARY_SYSTEM,
    CharEstimate,
    ContextPolicy,
    ContextState,
    apply_context,
    calibrated,
    clearable,
    compactable,
    observed_ratio,
)
from kit.llm.adapters.scripted import SCRIPTED_CAPABILITIES
from kit.llm.capabilities import Modality
from kit.llm.errors import AdapterError, ContextLengthError
from kit.llm.ledger import Ledger
from kit.llm.types import ImageBlock, Message, Request, Role, TextBlock
from kit.messages import ArtifactRef, StoredMessage, to_model, to_stored
from kit.runtime import (
    AGENT_LEDGER_LABELS,
    ContextCleared,
    ContextCompacted,
    MemoryEventSink,
    ModelCallFinished,
    ModelCallStarted,
)
from kit.testing import ScriptedModel, ScriptedReply, reply, tool_call
from kit.tools import Toolset, tool

WINDOW = 3000
MAX_OUT = 256
PAGES = 14
PAGE = "Lorem ipsum dolor sit amet, consectetur adipiscing elit. " * 20  # 1,140 characters
TASK = "Read pages 0 to 13 with fetch_page, one per turn, then report the last page's id."
CAPS = SCRIPTED_CAPABILITIES.model_copy(
    update={
        "context_window": WINDOW,
        "max_output_tokens": 1024,
        "default_max_output_tokens": MAX_OUT,
    }
)


@tool
async def fetch_page(n: int) -> str:
    """Fetch one page of the report."""
    return f"page {n} id=P{n:03d}\n{PAGE}"


def provider_window(request: Request) -> None:
    """The fake provider rejects a prompt that does not fit (as a real one returns 400)."""
    used = CharEstimate().count(request) + (request.max_output_tokens or MAX_OUT)
    if used > WINDOW:
        raise ContextLengthError(f"{used} tokens > window {WINDOW}")


def summariser(request: Request) -> bool:
    return request.system == DEFAULT_SUMMARY_SYSTEM


class Script:
    """The model's behaviour: one fetch per turn, then the answer; a summary when asked."""

    def __init__(self, summary: ScriptedReply | None = None) -> None:
        self.turns = 0
        self.summaries = 0
        self.summary = summary
        self.summary_requests: list[Request] = []

    def __call__(self, request: Request) -> ScriptedReply:
        if summariser(request):
            self.summaries += 1
            self.summary_requests.append(request)
            if self.summary is not None:
                return self.summary
            return reply(f"Pages read so far, last id seen P{self.turns - 1:03d}.")
        n = self.turns
        self.turns += 1
        if n < PAGES:
            return reply(tool_calls=[tool_call("fetch_page", {"n": n}, id=f"c{n}")])
        return reply(f"The last page id is P{PAGES - 1:03d}.")


def build_model(script: Script, *, fail_after: int | None = None) -> ScriptedModel:
    steps: list[Any] = [script] * (PAGES + 20)
    if fail_after is not None:
        steps[fail_after] = AdapterError("simulated crash")
    return ScriptedModel(steps, capabilities=CAPS, request_check=provider_window)


def agent(
    model: ScriptedModel, policy: ContextPolicy | None, events: MemoryEventSink, **kw: Any
) -> Agent:
    return Agent(
        name="reader",
        model=model,
        system="You read reports page by page.",
        tools=Toolset([fetch_page]),
        context_policy=policy,
        sinks=[events],
        **kw,
    )


def main_requests(model: ScriptedModel) -> list[Request]:
    return [r for r in model.requests if not summariser(r)]


# --------------------------------------------------------------------------- the loop


async def test_without_a_policy_the_run_overflows_the_window() -> None:
    events = MemoryEventSink()
    result = await agent(build_model(Script()), None, events).run(TASK)
    assert result.stop_reason is StopReason.CONTEXT_LENGTH
    assert not events.of_type(ModelCallStarted)[0].input_tokens_estimate  # off: no count


async def test_with_a_policy_it_clears_compacts_and_completes() -> None:
    events = MemoryEventSink()
    ledger = Ledger(index_labels=AGENT_LEDGER_LABELS)
    script = Script()
    model = build_model(script)
    ledger.attach(model)
    result = await agent(model, ContextPolicy(), events).run(TASK)

    assert result.completed, result.stop
    assert result.text == f"The last page id is P{PAGES - 1:03d}."
    cleared, compacted = events.of_type(ContextCleared), events.of_type(ContextCompacted)
    assert cleared
    assert compacted
    for e in cleared:
        assert e.tokens_before > e.trigger > e.goal
        assert e.tokens_after < e.tokens_before
    for e in compacted:  # after a clearing that did not reach the goal
        assert e.tokens_before > e.goal
        assert e.tokens_after < e.goal
    # every request fitted the window, and the task was in every main request
    for r in main_requests(model):
        assert CharEstimate().count(r) + MAX_OUT <= WINDOW
        assert TASK in "".join(
            b.text for m in r.messages for b in m.content if isinstance(b, TextBlock)
        )
    # the summary calls are billed, labelled and counted in the run's usage
    summaries = [e for e in ledger.entries if e.labels.get("call_purpose") == COMPACTION_PURPOSE]
    assert len(summaries) == script.summaries == len(compacted)
    assert result.usage.total_tokens == sum(e.tokens.total for e in ledger.entries)
    # the summariser read the original tool results, not the stubs of the clearing
    first = script.summary_requests[0].messages[0].text
    assert "id=P000" in first
    assert "cleared to save context" not in first
    # the stored history keeps every original tool result
    stored_results = [b for m in result.messages for b in m.content if b.type == "tool_result"]
    assert len(stored_results) == PAGES
    assert all(
        PAGE in "".join(c.text for c in b.content if isinstance(c, TextBlock))
        for b in stored_results
    )
    print(
        f"\n{len(main_requests(model))} turns, {len(cleared)} clearing(s), "
        f"{len(compacted)} compaction(s); peak estimate "
        f"{max(e.input_tokens_estimate or 0 for e in events.of_type(ModelCallStarted))} "
        f"of a {WINDOW - MAX_OUT}-token input budget"
    )


async def test_the_prefix_is_byte_stable_and_the_view_append_only_between_edits() -> None:
    events = MemoryEventSink()
    model = build_model(Script())
    result = await agent(model, ContextPolicy(), events).run(TASK)
    assert result.completed
    requests = main_requests(model)
    prefixes = {(r.system, tuple(t.model_dump_json() for t in r.tools)) for r in requests}
    assert len(prefixes) == 1  # system prompt and tool list identical on every turn
    # Between two calls the view only grows, except where a context edit committed.
    breaks = sum(
        1 for a, b in itertools.pairwise(requests) if b.messages[: len(a.messages)] != a.messages
    )
    edits = {e.turn for e in [*events.of_type(ContextCleared), *events.of_type(ContextCompacted)]}
    assert 0 < breaks <= len(edits)
    # a clearing leaves every message before the oldest newly cleared result unchanged
    first = events.of_type(ContextCleared)[0]
    before, after = requests[first.turn - 2], requests[first.turn - 1]
    cut = next(i for i, m in enumerate(after.messages) if m != before.messages[i])
    assert cut >= 1
    assert after.messages[:cut] == before.messages[:cut]


async def test_a_compaction_survives_a_kill_and_is_not_billed_twice() -> None:
    saver = InMemorySaver()
    ledger = Ledger(index_labels=AGENT_LEDGER_LABELS)
    events = MemoryEventSink()
    # Find where the first compaction happens, then crash the main call right after it.
    probe = build_model(Script())
    await agent(probe, ContextPolicy(), MemoryEventSink()).run(TASK)
    first_summary = next(i for i, r in enumerate(probe.requests) if summariser(r))

    script = Script()
    crashing = build_model(script, fail_after=first_summary + 1)
    ledger.attach(crashing)
    app: AgentApp = agent(crashing, ContextPolicy(), events, ledger=ledger).compile(saver)
    with pytest.raises(AdapterError):
        await app.run(TASK, thread_id="t")
    assert script.summaries == 1
    saved = ContextState.model_validate(
        (await app.graph.aget_state(app._config("t"))).values["agent_context"]
    )
    assert saved.compactions == 1
    assert saved.summary

    # A new process resumes the thread: the committed compaction is used, not redone.
    resumed = build_model(script)
    ledger.attach(resumed)
    app2 = agent(resumed, ContextPolicy(), events, ledger=ledger).compile(saver)
    result = await app2.resume("t")
    assert result.completed, result.stop
    assert not summariser(resumed.requests[0])  # the first call after the resume is the turn
    summaries = [e for e in ledger.entries if e.labels.get("call_purpose") == COMPACTION_PURPOSE]
    assert len(summaries) == script.summaries  # each compaction billed exactly once
    assert len(events.of_type(ContextCompacted)) == script.summaries


async def test_the_estimate_is_corrected_from_reported_usage() -> None:
    events = MemoryEventSink()
    model = build_model(Script())
    await agent(model, ContextPolicy(), events).run(TASK)
    estimates = [e.input_tokens_estimate or 0 for e in events.of_type(ModelCallStarted)]
    reported = [e.usage.total_input_tokens for e in events.of_type(ModelCallFinished)]
    edited = {e.turn for e in [*events.of_type(ContextCleared), *events.of_type(ContextCompacted)]}
    assert all(estimates)
    # The first call has no correction yet; a call right after a context edit uses the
    # ratio measured on the unedited view. The others: within 10%, typically within 1%.
    errors = [
        abs(est - rep) / rep
        for turn, (est, rep) in enumerate(zip(estimates, reported, strict=True), start=1)
        if turn > 1 and turn not in edited
    ]
    assert len(errors) >= 6
    assert max(errors) < 0.10, errors
    assert sorted(errors)[len(errors) // 2] < 0.01, errors


async def test_a_summary_cut_at_its_limit_is_kept_and_a_failing_one_is_retried_once() -> None:
    cut = Script(summary=reply("Pages 0-5 read, ids P000 to", stop="max_tokens"))
    result = await agent(build_model(cut), ContextPolicy(), MemoryEventSink()).run(TASK)
    assert result.completed
    assert cut.summaries == 1  # used as it is (marked), not asked again

    events = MemoryEventSink()
    empty = Script(summary=reply(""))
    result = await agent(build_model(empty), ContextPolicy(), events).run(TASK)
    assert result.completed  # clearing alone keeps it going here
    assert empty.summaries == 2  # MAX_SUMMARY_FAILURES billed attempts, then clearing only
    assert not events.of_type(ContextCompacted)


async def test_no_compaction_when_the_kept_turns_fill_the_threshold_themselves() -> None:
    @tool
    async def fetch_page(n: int) -> str:  # each result about 850 tokens of a 2,744 budget
        """Fetch one page of the report."""
        return f"page {n} id=P{n:03d}\n" + PAGE * 3

    script = Script()
    model = ScriptedModel([script] * 40, capabilities=CAPS)
    result = await Agent(
        name="reader",
        model=model,
        system="You read reports page by page.",
        tools=Toolset([fetch_page]),
        context_policy=ContextPolicy(),
    ).run(TASK)
    assert result.completed
    assert script.summaries == 0  # compacting could not get it under the threshold


# --------------------------------------------------------------------------- planning


def stored(role: Role, text: str, i: int, *, call: str | None = None) -> StoredMessage:
    at = datetime(2026, 1, 1, tzinfo=UTC)
    if role is Role.ASSISTANT and call:
        block: dict[str, Any] = {"type": "tool_call", "id": call, "name": "t", "arguments": {}}
    elif role is Role.TOOL:
        block = {"type": "tool_result", "tool_call_id": call or "x", "name": "t", "content": text}
    else:
        block = {"type": "text", "text": text}
    msg = Message.model_validate({"role": role.value, "content": [block]})
    return to_stored(msg, id=f"m{i}", created_at=at)


def conversation(turns: int) -> list[StoredMessage]:
    out = [stored(Role.USER, "task", 0)]
    for k in range(turns):
        out.append(stored(Role.ASSISTANT, "", len(out), call=f"c{k}"))
        out.append(stored(Role.TOOL, "x" * 500, len(out), call=f"c{k}"))
    return out


def test_clearable_keeps_the_most_recent_results_and_skips_small_ones() -> None:
    msgs = conversation(4)
    msgs[2] = stored(Role.TOOL, "ok", 2, call="c0")  # smaller than its stub
    ids = clearable(msgs, ContextState(), ContextPolicy(keep_tool_results=2))
    assert ids == ["m4"]
    assert clearable(msgs, ContextState(cleared=["m4"]), ContextPolicy(keep_tool_results=2)) == []


def test_compactable_keeps_the_latest_user_turn_and_the_recent_turns() -> None:
    msgs = conversation(4)  # m0 user, (m1,m2) ... (m7,m8)
    assert compactable(msgs, ContextState(), ContextPolicy(keep_turns=2)) == [
        "m1",
        "m2",
        "m3",
        "m4",
    ]
    assert compactable(conversation(2), ContextState(), ContextPolicy(keep_turns=2)) == []
    # a later user message is the protected one; the earlier one may be compacted
    later = [
        *msgs,
        stored(Role.USER, "next task", 9),
        stored(Role.ASSISTANT, "a", 10),
        stored(Role.ASSISTANT, "b", 11),
    ]
    ids = compactable(later, ContextState(), ContextPolicy(keep_turns=2))
    assert "m9" not in ids
    assert "m0" in ids
    assert ids[-1] == "m8"


def test_apply_context_gives_a_valid_view_with_the_summary_first() -> None:
    msgs = conversation(4)
    state = ContextState(cleared=["m6"], compacted=["m1", "m2", "m3", "m4"], summary="did 2 pages")
    view = apply_context(msgs, state)
    assert [m.id for m in view] == ["m0", "m5", "m6", "m7", "m8"]
    model_view = to_model(view)
    Request(messages=model_view).validate_conversation()
    first = [b.text for b in model_view[0].content if isinstance(b, TextBlock)]
    assert first[0].endswith("did 2 pages")  # merged into the task message
    assert first[1] == "task"
    assert "cleared to save context (500 characters)" in model_view[2].tool_results[0].text
    assert to_model(msgs)[6].tool_results[0].text == "x" * 500  # the input is untouched


def test_counter_and_ratio() -> None:
    r = Request(messages=[Message.user("a" * 400)], system="b" * 40)
    assert CharEstimate().count(r) == 110 + 4 * 2
    assert observed_ratio(100, 150) == 1.5
    assert observed_ratio(100, 0) is None
    assert observed_ratio(100, 10_000) == 4.0
    assert calibrated(100, 1.5) == 150
    assert calibrated(100, None) == 100


# --------------------------------------------------------------------------- artifacts


async def test_an_expired_artifact_reference_is_not_resolved() -> None:
    t0 = datetime(2026, 1, 1, 12, tzinfo=UTC)
    clock = {"now": t0}
    store: dict[str, ImageBlock] = {}

    def offload(image: ImageBlock) -> ArtifactRef:
        ref = ArtifactRef(
            artifact_id=f"img{len(store)}",
            media_type=image.media_type or "image/png",
            description="the sketch",
            expires_at=clock["now"] + timedelta(minutes=5),
        )
        store[ref.artifact_id] = image
        return ref

    @tool
    async def wait(minutes: int) -> str:
        """Let time pass."""
        clock["now"] += timedelta(minutes=minutes)
        return "waited"

    caps = SCRIPTED_CAPABILITIES.model_copy(
        update={"input_modalities": frozenset({Modality.TEXT, Modality.IMAGE})}
    )
    model = ScriptedModel(
        [
            reply(tool_calls=[tool_call("wait", {"minutes": 1})]),
            reply(tool_calls=[tool_call("wait", {"minutes": 10})]),
            reply("done"),
        ],
        capabilities=caps,
    )
    image = ImageBlock(media_type="image/png", data="aGVsbG8=")
    result = await Agent(
        name="viewer",
        model=model,
        tools=Toolset([wait]),
        artifact_offloader=offload,
        artifact_resolver=lambda ref: store.get(ref.artifact_id),
        now=lambda: clock["now"],
    ).run(Message(role=Role.USER, content=[TextBlock(text="look"), image]))
    assert result.completed
    first, second, third = (r.messages[0].content[1] for r in model.requests)
    assert isinstance(first, ImageBlock)
    assert isinstance(second, ImageBlock)
    assert isinstance(third, TextBlock)  # 11 min: expired, a placeholder
    assert third.text == "[image img0 (image/png) omitted, expired: the sketch]"
    assert result.messages[0].content[1].type == "artifact_ref"  # stored by reference
