"""Dangling-tool-call repair."""

from __future__ import annotations

import pytest

from kit.llm.types import Message, Request, Role, TextBlock, ToolCallBlock, ToolResultBlock
from kit.messages import (
    NO_RESULT_READ_TEXT,
    NO_RESULT_SIDE_EFFECT_TEXT,
    NO_RESULT_TEXT,
    TRUNCATED_ARGS_TEXT,
    RepairResult,
    repair_tool_calls,
)
from kit.tools import SideEffect, Toolset, tool


def tc(id: str, name: str = "search") -> ToolCallBlock:  # noqa: A002
    return ToolCallBlock(id=id, name=name, arguments={"q": id}, provider="p", raw={"id": id})


def res(id: str, text: str = "ok") -> ToolResultBlock:  # noqa: A002
    return ToolResultBlock(tool_call_id=id, name="search", content=[TextBlock(text=text)])


USER = Message.user("go")
ANSWER = Message.assistant("done")


def assistant(*ids: str) -> Message:
    return Message.assistant("calling", *(tc(i) for i in ids))


def truncated() -> Message:
    return Message.assistant(
        "calling",
        ToolCallBlock(id="t", name="search", arguments={}, invalid_arguments='{"q": "unfini'),
    )


CASES: dict[str, list[Message]] = {
    "trailing_unanswered": [USER, assistant("a", "b")],
    "unanswered_then_user": [USER, assistant("a"), Message.user("hello?")],
    "partial": [USER, assistant("a", "b", "c"), Message.tool(res("b")), ANSWER],
    "orphan_result": [USER, assistant("a"), Message.tool(res("a"), res("zzz")), ANSWER],
    "duplicate_result": [USER, assistant("a"), Message.tool(res("a", "1"), res("a", "2")), ANSWER],
    "orphan_tool_message": [USER, Message.tool(res("x")), ANSWER],
    "orphan_after_text_assistant": [USER, ANSWER, Message.tool(res("x")), Message.user("more")],
    "split_and_reordered": [
        USER,
        assistant("a", "b"),
        Message.tool(res("b")),
        Message.tool(res("a")),
        ANSWER,
    ],
    "truncated_max_tokens": [USER, truncated()],
    "empty_assistant": [USER, Message(role="assistant", content=[]), Message.user("again")],  # type: ignore[arg-type]
    "duplicate_call_id": [
        USER,
        Message.assistant(tc("a"), tc("a")),
        Message.tool(res("a")),
        ANSWER,
    ],
    "late_result_after_interjection": [
        USER,
        assistant("t"),
        Message.user("hurry up"),
        Message.tool(res("t", "RENDERED, $0.40 spent")),
    ],
    "result_answering_an_earlier_turn": [
        USER,
        assistant("a", "b"),
        Message.tool(res("a")),
        Message.user("next"),
        assistant("c"),
        Message.tool(res("c"), res("b", "late b")),
    ],
    "empty_text_block_next_to_call": [
        USER,
        Message.assistant(TextBlock(text=""), tc("a")),
        Message.tool(res("a")),
    ],
    "two_damaged_turns": [
        USER,
        assistant("a"),
        Message.user("still there?"),
        assistant("b", "c"),
        Message.tool(res("c"), res("c")),
    ],
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_repair_produces_valid_conversation(name: str) -> None:
    history = CASES[name]
    assert Request(messages=history).conversation_problems(), "case must start out broken"
    result = repair_tool_calls(history)
    Request(messages=result.messages).validate_conversation()
    assert result.changed


@pytest.mark.parametrize("name", sorted(CASES))
def test_repair_is_idempotent_and_does_not_mutate(name: str) -> None:
    history = CASES[name]
    snapshot = [m.model_dump() for m in history]
    ids = [id(m) for m in history]
    first = repair_tool_calls(history)
    second = repair_tool_calls(first.messages)
    assert second.messages == first.messages
    assert second.actions == []
    assert [m.model_dump() for m in history] == snapshot
    assert [id(m) for m in history] == ids


def kinds(result: RepairResult) -> list[str]:
    return [a.kind for a in result.actions]


def test_trailing_calls_get_interrupted_results_in_call_order() -> None:
    result = repair_tool_calls(CASES["trailing_unanswered"])
    tool_msg = result.messages[-1]
    assert [r.tool_call_id for r in tool_msg.tool_results] == ["a", "b"]
    assert all(r.is_error for r in tool_msg.tool_results)
    assert tool_msg.tool_results[0].name == "search"
    assert tool_msg.tool_results[0].text == NO_RESULT_TEXT.format(name="search")
    assert "may or may not have executed" in tool_msg.tool_results[0].text
    assert kinds(result) == ["synthesized_result", "synthesized_result"]
    assert [(a.message_index, a.tool_call_id) for a in result.actions] == [(1, "a"), (1, "b")]


def test_tool_message_inserted_before_following_user_message() -> None:
    result = repair_tool_calls(CASES["unanswered_then_user"])
    assert [m.role.value for m in result.messages] == ["user", "assistant", "tool", "user"]


def test_partial_results_keep_real_ones_and_fill_gaps() -> None:
    history = CASES["partial"]
    result = repair_tool_calls(history)
    results = result.messages[2].tool_results
    assert [r.tool_call_id for r in results] == ["a", "b", "c"]
    assert [r.is_error for r in results] == [True, False, True]
    assert results[1] is history[2].tool_results[0]
    assert kinds(result) == ["synthesized_result", "synthesized_result"]


def test_orphan_and_duplicate_results_dropped() -> None:
    orphan = repair_tool_calls(CASES["orphan_result"])
    assert [r.tool_call_id for r in orphan.messages[2].tool_results] == ["a"]
    assert kinds(orphan) == ["dropped_orphan_result"]
    dup = repair_tool_calls(CASES["duplicate_result"])
    assert [r.text for r in dup.messages[2].tool_results] == ["1"]  # first one wins
    assert kinds(dup) == ["dropped_duplicate_result"]


def test_orphan_tool_messages_dropped() -> None:
    result = repair_tool_calls(CASES["orphan_tool_message"])
    assert result.messages == [USER, ANSWER]
    assert kinds(result) == ["dropped_orphan_tool_message"]
    assert result.actions[0].message_index == 1


def test_split_results_merged_and_reordered() -> None:
    result = repair_tool_calls(CASES["split_and_reordered"])
    assert [m.role.value for m in result.messages] == ["user", "assistant", "tool", "assistant"]
    assert [r.tool_call_id for r in result.messages[2].tool_results] == ["a", "b"]
    assert not any(r.is_error for r in result.messages[2].tool_results)
    assert kinds(result) == ["merged_tool_messages", "reordered_results"]


def test_truncated_call_gets_specific_message_and_assistant_kept() -> None:
    history = CASES["truncated_max_tokens"]
    result = repair_tool_calls(history)
    assert result.messages[1] is history[1]
    (r,) = result.messages[2].tool_results
    assert r.is_error
    assert r.text == TRUNCATED_ARGS_TEXT.format(name="search")
    assert result.actions[0].detail == "truncated arguments"


def test_empty_message_and_duplicate_call_ids_dropped() -> None:
    empty = repair_tool_calls(CASES["empty_assistant"])
    assert [m.role.value for m in empty.messages] == ["user", "user"]
    assert kinds(empty) == ["dropped_empty_message"]
    dup = repair_tool_calls(CASES["duplicate_call_id"])
    assert [c.id for c in dup.messages[1].tool_calls] == ["a"]
    assert kinds(dup) == ["dropped_duplicate_call"]


def test_valid_history_untouched_same_objects() -> None:
    history = [USER, assistant("a", "b"), Message.tool(res("a"), res("b")), ANSWER]
    result = repair_tool_calls(history)
    assert result.actions == []
    assert not result.changed
    assert all(a is b for a, b in zip(result.messages, history, strict=True))


def test_close_trailing_calls_false_leaves_pending_calls_for_executor() -> None:
    history = [USER, assistant("x"), Message.user("u"), assistant("a")]
    result = repair_tool_calls(history, close_trailing_calls=False)
    # The earlier damaged turn is repaired; the final assistant turn is left pending.
    assert [m.role.value for m in result.messages] == [
        "user",
        "assistant",
        "tool",
        "user",
        "assistant",
    ]
    assert result.messages[-1] is history[-1]
    problems = Request(messages=result.messages).conversation_problems()
    assert len(problems) == 1
    assert "unanswered tool calls ['a']" in problems[0]


def test_late_result_is_relocated_not_discarded() -> None:
    history = CASES["late_result_after_interjection"]
    result = repair_tool_calls(history)
    assert [m.role.value for m in result.messages] == ["user", "assistant", "tool", "user"]
    (r,) = result.messages[2].tool_results
    assert r.text == "RENDERED, $0.40 spent"
    assert not r.is_error
    assert kinds(result) == ["relocated_result"]
    assert result.actions[0].message_index == 3


def test_result_found_after_a_later_turn_answers_its_own_call() -> None:
    result = repair_tool_calls(CASES["result_answering_an_earlier_turn"])
    assert [r.text for r in result.messages[2].tool_results] == ["ok", "late b"]
    assert [r.tool_call_id for r in result.messages[5].tool_results] == ["c"]
    assert kinds(result) == ["relocated_result"]


def test_missing_result_wording_depends_on_side_effect_class() -> None:
    @tool(side_effect="spend")
    async def render(shot: str) -> str:
        return ""

    @tool
    async def search(q: str) -> str:
        return ""

    history = [
        USER,
        Message.assistant(tc("r", "render"), tc("s", "search"), tc("x", "unknown_tool")),
    ]
    for lookup in (
        Toolset([render, search]).side_effect_of,
        {"render": "spend", "search": SideEffect.READ},
        {"render": SideEffect.SPEND, "search": "read"}.get,
    ):
        texts = [
            r.text
            for r in repair_tool_calls(history, side_effects=lookup).messages[-1].tool_results
        ]
        assert texts == [
            NO_RESULT_SIDE_EFFECT_TEXT.format(name="render", side_effect="spend"),
            NO_RESULT_READ_TEXT.format(name="search"),
            NO_RESULT_TEXT.format(name="unknown_tool"),
        ]
    assert "check whether it took effect" in texts[0]
    assert "safe to call it again" in texts[1]
    for text in texts:
        assert "was not executed" not in text


def test_empty_text_blocks_removed() -> None:
    result = repair_tool_calls(CASES["empty_text_block_next_to_call"])
    assert result.messages[1].content == [tc("a")]
    assert kinds(result) == ["dropped_empty_text"]


def test_unfixable_problems_are_reported_not_hidden() -> None:
    empty_first = [Message(role=Role.USER, content=[]), Message.assistant("hi")]
    result = repair_tool_calls(empty_first)
    assert kinds(result) == ["dropped_empty_message", "unrepaired"]
    assert result.unrepaired == ["the first message is from 'assistant', not 'user'"]
    assert repair_tool_calls([]).unrepaired == ["the conversation is empty"]
    # Idempotent in what it reports, and the fixable part stays fixed.
    again = repair_tool_calls(result.messages)
    assert again.messages == result.messages
    assert not again.changed
    assert again.unrepaired == result.unrepaired


def test_fixable_cases_report_nothing_unrepaired() -> None:
    for name, history in CASES.items():
        assert repair_tool_calls(history).unrepaired == [], name
