"""The research eval (``evals/research.py``) offline: the scoring functions, the clauses N1
to N5 and the loop metrics on hand-built inputs, and a small run on a scripted model over
the bundled corpus (fake embedder)."""

from __future__ import annotations

import re
from typing import Any

import pytest

from evals.datasets import load_briefs, load_retrieval_queries
from evals.report import render_markdown
from evals.research import (
    CAVEATS,
    HEADER_CAVEAT,
    LOOP_WORDING,
    default_rule,
    loop_metrics,
    matched_scores,
    research_report,
    run_research_eval,
)
from evals.security import MemoryIndex
from kit.llm.types import Request, Role, TextBlock, ToolResultBlock
from kit.testing import ScriptedModel, ScriptedReply, reply, tool_call
from serve.offline import offline_responder
from studio.rag import FakeEmbedder, FakeReranker, Retriever, load_corpus


def question(n: int = 2, **kw: Any) -> dict[str, Any]:
    return {
        "n": n,
        "precision": 0.5,
        "fixed_precision": 0.5,
        "recall": 0.5,
        "fixed_recall": 0.5,
        "production_hit": True,
        "fixed4_hit": True,
        "topped_up": False,
        **kw,
    }


def brief(**kw: Any) -> dict[str, Any]:
    return {"topped_up": False, "stop_reason": "completed", **kw}


def results(questions: list[dict[str, Any]], briefs: list[dict[str, Any]]) -> list[bool]:
    return [c.passed for c in default_rule(questions, briefs)]


def test_matched_scores() -> None:
    assert matched_scores([], 2) == (0.0, 0.0)
    assert matched_scores([{0}, set()], 2) == (0.5, 0.5)
    assert matched_scores([{0, 1}, {1}], 2) == (1.0, 1.0)
    assert matched_scores([set()], 0) == (0.0, 0.0)


def test_the_rule_passes_on_a_tie_and_fails_each_clause_on_its_own() -> None:
    qs, bs = [question() for _ in range(32)], [brief() for _ in range(21)]
    assert results(qs, bs) == [True] * 5  # a tie passes
    worse = [question(precision=0.4), *qs[1:]]
    assert results(worse, bs) == [False, True, True, True, True]
    worse = [question(recall=0.4), *qs[1:]]
    assert results(worse, bs) == [True, False, True, True, True]
    worse = [question(production_hit=False), *qs[1:]]
    assert results(worse, bs) == [True, True, False, True, True]
    # N4: at most 8 of 32 topped up in A, 5 of 21 in B
    a9 = [question(topped_up=True) for _ in range(9)] + qs[9:]
    assert results(a9, bs)[3] is False
    a8 = [question(topped_up=True) for _ in range(8)] + qs[8:]
    assert results(a8, bs)[3] is True
    b6 = [brief(topped_up=True) for _ in range(6)] + bs[6:]
    assert results(qs, b6)[3] is False
    # N5: at most 1 failure stop of 21; max_turns is a cap, not a failure
    b2 = [brief(stop_reason="model_error"), brief(stop_reason="loop_detected"), *bs[2:]]
    assert results(qs, b2)[4] is False
    b1 = [brief(stop_reason="context_length"), brief(stop_reason="max_turns"), *bs[2:]]
    assert results(qs, b1)[4] is True
    # questions where the agent kept nothing are not in N1 / N2
    none_kept = [question(n=0, precision=0.0, recall=0.0), *qs[1:]]
    assert results(none_kept, bs)[:2] == [True, True]


def test_loop_metrics() -> None:
    runs = [
        {  # one search, kept from it: a selection step
            "searches": [{"turn": 1}],
            "kept": [{"first_search": 0}],
            "agent_ids": ["a#0"],
            "fixed_ids": ["a#0"],
            "stop_reason": "completed",
        },
        {  # kept nothing from the first search, searched again, kept from the second
            "searches": [{"turn": 1}, {"turn": 2}],
            "kept": [{"first_search": 1}],
            "agent_ids": ["b#0"],
            "fixed_ids": ["a#0"],
            "stop_reason": "max_turns",
            "search_cap_hit": True,
        },
        {  # two searches in one turn: the second was not issued after seeing a result
            "searches": [{"turn": 1}, {"turn": 1}],
            "kept": [{"first_search": 1}],
            "agent_ids": ["c#0"],
            "fixed_ids": ["c#0"],
            "stop_reason": "completed",
        },
    ]
    m = loop_metrics(runs)
    assert (m["a_later_kept"], m["a_kept"]) == (1, 3)
    assert m["b_searched_again"] == 1
    assert (m["c_not_in_fixed"], m["c_agent_passages"]) == (1, 3)
    assert m["d_searches"] == {1: 1, 2: 2}
    assert (m["d_completed"], m["d_max_turns"], m["d_search_cap_hit"]) == (2, 1, 1)


def test_the_report_states_the_rule_its_denominators_and_the_caveats() -> None:
    qs = [{**question(), "id": f"q{i}", "searches": [], "kept": [], "stop_reason": "completed",
           "agent_ids": [], "fixed_ids": []} for i in range(32)]  # fmt: skip
    bs = [
        {
            **brief(),
            "id": f"b{i}",
            "searches": [{"query": "fox", "turn": 1}],
            "kept": [{"chunk_id": "a#0", "reason": "fits", "first_search": 0}],
            "agent_ids": ["a#0"],
            "fixed_ids": ["a#0", "b#0"],
            "handed_on_ids": ["a#0", "c#0"],
            "agent_passages": 2,
            "fixed_passages": 2,
            "overlap": 1,
            "topped_up_passages": 0,
            "context_cleared": 0,
            "loop_nudges": 0,
            "agent_seconds": 3.0,
            "fixed_seconds": 1.0,
            "added_seconds": 2.0,
            "input_tokens": 900,
            "output_tokens": 50,
        }
        for i in range(21)
    ]
    report = research_report(qs, bs, {"date": "2026-12-01 00:00 UTC", "model": "m/x"})
    md = render_markdown(report)
    assert report.eval == "research"
    assert HEADER_CAVEAT in md
    assert LOOP_WORDING in md
    for caveat in CAVEATS:
        assert caveat in md
    assert "Overall: PASS" in md
    assert re.search(r"\| N3, what the writer gets \| A, all 32 \|", md)
    assert "B (21)" in md
    assert report.summary["rule_passed"] is True
    assert report.summary["b_added_seconds_p50"] == 2.0
    assert report.summary["b_tokens_p50"] == 950


def _question_rule(request: Request) -> ScriptedReply:
    """The scripted agent for the question prompt: search the question, keep the first
    id shown, answer."""
    messages = request.messages
    tools = [m for m in messages if m.role is Role.TOOL]
    if not tools:
        found = re.search(r"^Question: (.*)$", messages[0].text, re.MULTILINE)
        args = {"query": (found.group(1) if found else "x")[:200], "scope": "library"}
        return reply(tool_calls=[tool_call("search", args)])
    if len(tools) == 1:
        shown = "".join(
            c.text
            for b in tools[0].content
            if isinstance(b, ToolResultBlock)
            for c in b.content
            if isinstance(c, TextBlock)
        )
        ids = re.findall(r'<passage id="(p\d+)"', shown)[:1]
        if ids:
            return reply(tool_calls=[tool_call("keep", {"passage_id": ids[0], "reason": "r"})])
    return reply("Done.")


@pytest.mark.timeout(120)
async def test_a_small_run_on_a_scripted_model() -> None:
    offline = offline_responder()

    def respond(request: Request) -> ScriptedReply:
        if request.metadata.get("prompt") == "research/question":
            return _question_rule(request)
        return offline(request)

    documents = load_corpus()
    retriever = Retriever(MemoryIndex(FakeEmbedder(), documents), FakeReranker())
    report = await run_research_eval(
        ScriptedModel([respond] * 100),
        retriever,
        questions=load_retrieval_queries(),
        documents=documents,
        briefs=load_briefs(),
        model_label="scripted/x",
        retrieval_label="fake embedder + fake reranker, in memory",
        limit=3,
    )
    a = [c for c in report.cases if c["part"] == "A"]
    b = [c for c in report.cases if c["part"] == "B"]
    assert len(a) == len(b) == 3
    for q in a:
        assert q["n"] == 1
        assert q["stop_reason"] == "completed"
        assert q["topped_up"]  # one kept: fewer than 2 library passages
        assert len(q["production_ids"]) == 4
        assert q["production_ids"][0] == q["agent_ids"][0]
        assert [s["turn"] for s in q["searches"]] == [1]
    for c in b:
        assert c["stop_reason"] == "completed"
        assert len(c["agent_ids"]) == 2  # the offline rule keeps two
        assert not c["topped_up"]
        assert c["handed_on_ids"][:2] == c["agent_ids"]
        assert [k["reason"] for k in c["kept"]] == ["offline test model"] * 2
    md = render_markdown(report)
    assert "A: retrieval-queries" in md
    assert "research/question@" in md
    assert "research/agent@" in md
    assert len(report.tables[0].rows) == 5
