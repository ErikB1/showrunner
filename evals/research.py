"""Research eval: the research agent against today's fixed searches, on a rule fixed before
the run.

::

    uv run python -m evals.run research --model ollama/qwen3:8b

Live (the model and the real retrieval stack: the ``ml`` extra, the library index in
Postgres), temperature 0, no seed, one sample per case. One report,
``evals/reports/research-<model>-<date>.md`` and ``.json``.

A. Labelled questions (``retrieval.yaml``, 32)
----------------------------------------------
The agent runs with its own tools, caps and code (:mod:`studio.stages.research_agent`) on
a **question prompt** (``research/question``), library only, and hands on the ``n``
passages it kept (0 to 4). Against it, **fixed, matched**: the first ``n`` passages of
one library search for the verbatim question. Over the questions with ``n >= 1``:
precision@n (passages that hit a labelled span, of ``n``) and span recall@n (labelled
spans hit, of the question's spans). Hits are the retrieval eval's
(:func:`evals.datasets.resolve_evidence`, ``_hits_by_rank``): a passage hits a span when
its source matches and its character range overlaps the span.

The **production rule** measures what the writer would get: the kept passages plus the
top-up, which here (one question, not a brief's three fixed queries) adds the fresh
passages of the question's own fixed search, in rank order, until there are 4 in all
whenever the agent kept fewer than 2 (every A passage is a library passage). It is
counted as questions with at least one hit, out of 32, against the fixed search's top 4.

B. The real task on the briefs (``briefs.yaml``, 21)
----------------------------------------------------
Research only, both modes, on the ground-truth briefs (:func:`evals.datasets.case_brief`,
no reference files): the fixed result, and the agent's (``research/agent`` prompt, the
stage's guarantee, top-up and order). Per mode: passages handed on, overlap with the
fixed set, top-ups, stop reasons, context clearings, loop nudges, tokens and seconds, and
per brief both passage lists with the agent's reasons. B has no relevance labels, so it
makes no quality claim.

Did the loop decide anything? (reported, not part of the rule)
--------------------------------------------------------------
(a) kept passages first shown by a search issued after the agent had seen an earlier
result (a later turn than its first search), of all kept passages; (b) runs where the
agent searched again after a search from which it kept nothing; (c) agent passages not in
the fixed set; (d) searches per run, and runs that stopped by the model's own choice
versus at a cap (``max_turns``; the search caps are counted as runs that hit one).
:data:`LOOP_WORDING` is fixed in advance.

The default rule (fixed before the run)
---------------------------------------
All clauses must pass; a tie passes (:func:`default_rule`).

======  ===================================================  ==========================
clause  data                                                 rule
======  ===================================================  ==========================
N1      A, questions where the agent kept n >= 1             mean precision@n of the
                                                             agent >= fixed top-n
N2      the same questions                                   mean span recall@n of the
                                                             agent >= fixed top-n
N3      A, all 32                                            questions with >= 1 hit in
                                                             what the production rule
                                                             hands on >= fixed top-4's
N4      A and B                                              runs where the top-up was
                                                             used <= 8 of 32 (A) and
                                                             <= 5 of 21 (B)
N5      B                                                    runs that ended in a
                                                             failure stop <= 1 of 21
======  ===================================================  ==========================

Failure stops (:data:`FAILURE_STOPS`): ``model_error``, ``context_length``, ``refusal``,
``max_tokens``, ``loop_detected``. ``max_turns`` and the search caps are caps, reported
under (d); the other budget stops (``budget_time``: the agent's 240 s, ``budget_tokens``,
``budget_dollars``) are ceilings too, not failure stops, and appear in the stop reasons.
"""

from __future__ import annotations

import statistics
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from evals.datasets import (
    BriefDataset,
    ResolvedQuery,
    RetrievalDataset,
    case_brief,
    resolve_evidence,
)
from evals.report import EvalReport, Table, source_hash
from evals.retrieval import _hits_by_rank
from kit.llm.adapters.base import ChatModel
from kit.llm.types import Effort, TextBlock, ToolResultBlock
from kit.prompts import FilePromptSource, PromptSource
from kit.runtime import ContextCleared, Event, LoopDetected, MemoryEventSink, new_id
from studio.rag import Document, Passage, Retriever, SearchFilter
from studio.stages.research import (
    AGENT_PROMPT,
    MAX_PASSAGES,
    MIN_LIBRARY_PASSAGES,
    PROMPT_DIR,
    AgentResearch,
    ResearchResult,
    ResearchStage,
    research_queries,
)
from studio.stages.research_agent import (
    MAX_KEPT,
    MAX_REFERENCE_SEARCHES,
    MAX_SEARCHES,
    AgentPick,
    brief_view,
    run_research_agent,
)

__all__ = [
    "CAVEATS",
    "FAILURE_STOPS",
    "HEADER_CAVEAT",
    "LOOP_WORDING",
    "N4_A_MAX",
    "N4_B_MAX",
    "N5_MAX",
    "QUESTION_PROMPT",
    "RESEARCH_CODE",
    "Clause",
    "default_rule",
    "loop_metrics",
    "matched_scores",
    "run_research_eval",
]

QUESTION_PROMPT = "research/question"
RESEARCH_CODE = (
    "evals/research.py",
    "studio/stages/research.py",
    "studio/stages/research_agent.py",
    "studio/prompts/research/*.j2",
    "studio/rag/*.py",
    "kit/agents/loop.py",
    "kit/context/*.py",
    "kit/tools/*.py",
)
"""The code the eval exercises (its report stamp)."""

FAILURE_STOPS = frozenset(
    {"model_error", "context_length", "refusal", "max_tokens", "loop_detected"}
)
N4_A_MAX = 8
N4_B_MAX = 5
N5_MAX = 1
SEARCH_LIMIT_TEXT = "search limit reached"

HEADER_CAVEAT = (
    "N1–N3 measure single labelled questions with a question prompt; N4–N5 describe 21 "
    "briefs without quality labels; brief quality and reference-file quality are not "
    "measured."
)
LOOP_WORDING = (
    "If (a) is near 0 and (b) is 0, the agent behaved like one query-writing call plus a "
    "selection step, not like an iterative search."
)
CAVEATS = (
    "A uses a question prompt (research/question), not the deployed brief prompt (research/agent).",
    "The labels were not written independently of the retriever.",
    "Fixed top-5 already finds a labelled passage for 31 of 32 questions "
    "(evals/reports/retrieval-baai-bge-small-en-v1.5-2026-11-26.md, full pipeline, hit@5).",
    "Temperature 0, no seed, one sample per case.",
    "32 and 21 cases are small samples.",
)


# =========================================================================== scoring


def matched_scores(ranked: Sequence[set[int]], n_spans: int) -> tuple[float, float]:
    """(precision@n, span recall@n) of ``ranked`` (the spans each of the n passages hits):
    passages that hit a span, of n; spans hit, of ``n_spans``."""
    if not ranked:
        return 0.0, 0.0
    precision = sum(1 for hits in ranked if hits) / len(ranked)
    covered: set[int] = set().union(*ranked)
    recall = len(covered) / n_spans if n_spans else 0.0
    return precision, recall


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return statistics.fmean(values) if values else 0.0


@dataclass(frozen=True)
class Clause:
    """One clause of the default rule, with its numbers."""

    name: str
    data: str
    rule: str
    agent: str
    against: str
    passed: bool

    def row(self) -> list[str]:
        return [
            self.name,
            self.data,
            self.rule,
            self.agent,
            self.against,
            "PASS" if self.passed else "FAIL",
        ]


def default_rule(
    questions: Sequence[Mapping[str, Any]], briefs: Sequence[Mapping[str, Any]]
) -> list[Clause]:
    """The clauses N1 to N5 (module docstring) on the per-case records of A
    (``questions``: ``n``, ``precision``, ``fixed_precision``, ``recall``,
    ``fixed_recall``, ``production_hit``, ``fixed4_hit``, ``topped_up``) and B
    (``briefs``: ``topped_up``, ``stop_reason``). A tie passes."""
    kept = [q for q in questions if q["n"] >= 1]
    p_agent, p_fixed = (
        _mean(q["precision"] for q in kept),
        _mean(q["fixed_precision"] for q in kept),
    )
    r_agent, r_fixed = _mean(q["recall"] for q in kept), _mean(q["fixed_recall"] for q in kept)
    prod = sum(1 for q in questions if q["production_hit"])
    fixed4 = sum(1 for q in questions if q["fixed4_hit"])
    top_a = sum(1 for q in questions if q["topped_up"])
    top_b = sum(1 for b in briefs if b["topped_up"])
    failed = sum(1 for b in briefs if b["stop_reason"] in FAILURE_STOPS)
    nq, nb, nk = len(questions), len(briefs), len(kept)
    return [
        Clause(
            "N1, selection",
            f"A, questions where the agent kept n >= 1 ({nk} of {nq})",
            "matched precision@n of the agent >= fixed top-n",
            f"{p_agent:.3f}",
            f"{p_fixed:.3f}",
            nk > 0 and p_agent >= p_fixed,
        ),
        Clause(
            "N2, matched recall",
            f"the same {nk} questions",
            "matched span recall@n of the agent >= fixed top-n",
            f"{r_agent:.3f}",
            f"{r_fixed:.3f}",
            nk > 0 and r_agent >= r_fixed,
        ),
        Clause(
            "N3, what the writer gets",
            f"A, all {nq}",
            "questions with >= 1 hit among the passages handed on >= fixed top-4's count",
            f"{prod}/{nq}",
            f"{fixed4}/{nq}",
            prod >= fixed4,
        ),
        Clause(
            "N4, the agent does the work",
            f"A ({nq}) and B ({nb})",
            f"runs where the top-up was used <= {N4_A_MAX} of 32 in A and <= {N4_B_MAX} of 21 in B",
            f"A {top_a}/{nq}, B {top_b}/{nb}",
            f"<= {N4_A_MAX}, <= {N4_B_MAX}",
            top_a <= N4_A_MAX and top_b <= N4_B_MAX,
        ),
        Clause(
            "N5, reliability",
            f"B ({nb})",
            f"runs that ended in a failure stop <= {N5_MAX} of 21",
            f"{failed}/{nb}",
            f"<= {N5_MAX}",
            failed <= N5_MAX,
        ),
    ]


def loop_metrics(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Metrics (a) to (d) over agent runs, each a record with ``searches`` (``turn``
    each), ``kept`` (``first_search`` each), ``agent_ids`` and ``fixed_ids`` (chunk ids),
    ``stop_reason`` and ``search_cap_hit``."""
    kept_total = later = 0
    searched_again = 0
    not_fixed = agent_total = 0
    stops: Counter[str] = Counter()
    searches: list[int] = []
    capped = 0
    for run in runs:
        turns = [int(s["turn"]) for s in run["searches"]]
        first_turn = min(turns) if turns else 0
        for k in run["kept"]:
            kept_total += 1
            if turns and turns[int(k["first_search"])] > first_turn:
                later += 1
        kept_from = {int(k["first_search"]) for k in run["kept"]}
        if any(i not in kept_from and any(t > turn for t in turns) for i, turn in enumerate(turns)):
            searched_again += 1
        agent_ids = list(run["agent_ids"])
        agent_total += len(agent_ids)
        not_fixed += sum(1 for c in agent_ids if c not in set(run["fixed_ids"]))
        stops[str(run["stop_reason"])] += 1
        searches.append(len(turns))
        capped += bool(run.get("search_cap_hit"))
    return {
        "runs": len(runs),
        "a_later_kept": later,
        "a_kept": kept_total,
        "b_searched_again": searched_again,
        "c_not_in_fixed": not_fixed,
        "c_agent_passages": agent_total,
        "d_searches_mean": _mean(searches),
        "d_searches": dict(sorted(Counter(searches).items())),
        "d_completed": stops.get("completed", 0),
        "d_max_turns": stops.get("max_turns", 0),
        "d_search_cap_hit": capped,
        "stops": dict(sorted(stops.items())),
    }


# =========================================================================== running


def _items(passages: Sequence[Passage]) -> list[tuple[str, str, Any]]:
    return [(p.chunk_id, p.text, p.citation) for p in passages]


def _search_cap_hit(pick: AgentPick) -> bool:
    if pick.result is None:
        return False
    for message in pick.result.transcript:
        for block in message.content:
            if isinstance(block, ToolResultBlock) and any(
                isinstance(c, TextBlock) and c.text.startswith(SEARCH_LIMIT_TEXT)
                for c in block.content
            ):
                return True
    return False


def _trace(pick: AgentPick) -> dict[str, Any]:
    return {
        "stop_reason": pick.stop_reason,
        "turns": pick.turns,
        "searches": [
            {"query": s.query, "scope": s.scope, "turn": t}
            for s, t in zip(pick.searches, pick.search_turns, strict=True)
        ],
        "kept": [
            {"chunk_id": k.passage.chunk_id, "reason": k.reason, "first_search": k.first_search}
            for k in pick.kept
        ],
        "final_text": pick.final_text,
        "search_cap_hit": _search_cap_hit(pick),
        "input_tokens": pick.usage.input_tokens,
        "output_tokens": pick.usage.output_tokens,
    }


def _counts(events: Sequence[Event], run_id: str) -> tuple[int, int]:
    """(context clearings, loop nudges) of the run's events."""
    mine = [e for e in events if e.run_id == run_id]
    cleared = sum(1 for e in mine if isinstance(e, ContextCleared))
    nudges = sum(1 for e in mine if isinstance(e, LoopDetected) and e.action == "nudge")
    return cleared, nudges


async def _question_case(
    q: ResolvedQuery,
    *,
    model: ChatModel,
    retriever: Retriever,
    texts: dict[str, str],
    prompt: Any,
    effort: Effort | None,
    token: str,
    sink: MemoryEventSink,
) -> dict[str, Any]:
    run_id = f"eval-{token}-{q.id}"
    started = time.monotonic()
    pick = await run_research_agent(
        model,
        retriever,
        prompt.render(question=q.query, max_kept=MAX_KEPT, max_searches=MAX_SEARCHES),
        run_id=run_id,
        effort=effort,
        context_sinks=[sink],
    )
    seconds = time.monotonic() - started
    fixed = await retriever.search(
        q.query, k=MAX_PASSAGES, filters=SearchFilter(user_supplied=False)
    )
    fixed = [p for p in fixed if not p.citation.user_supplied]
    kept = [k.passage for k in pick.kept]
    n = len(kept)
    agent_ranked = _hits_by_rank(_items(kept), q, texts)
    fixed_ranked = _hits_by_rank(_items(fixed), q, texts)
    precision, recall = matched_scores(agent_ranked, len(q.spans))
    fixed_precision, fixed_recall = matched_scores(fixed_ranked[:n], len(q.spans))
    handed = list(kept)
    topped = n < MIN_LIBRARY_PASSAGES
    if topped:
        seen = {p.chunk_id for p in handed}
        for p in fixed:
            if len(handed) >= MAX_PASSAGES:
                break
            if p.chunk_id not in seen:
                handed.append(p)
                seen.add(p.chunk_id)
    production_ranked = _hits_by_rank(_items(handed), q, texts)
    cleared, nudges = _counts(sink.events, run_id)
    return {
        "id": q.id,
        "part": "A",
        "query": q.query,
        "difficulty": q.difficulty,
        "spans": len(q.spans),
        "n": n,
        "precision": precision,
        "recall": recall,
        "fixed_precision": fixed_precision,
        "fixed_recall": fixed_recall,
        "agent_ids": [p.chunk_id for p in kept],
        "agent_hits": [sorted(h) for h in agent_ranked],
        "fixed_ids": [p.chunk_id for p in fixed],
        "fixed_hits": [sorted(h) for h in fixed_ranked],
        "production_ids": [p.chunk_id for p in handed],
        "production_hit": any(production_ranked),
        "fixed4_hit": any(fixed_ranked[:MAX_PASSAGES]),
        "topped_up": topped,
        "context_cleared": cleared,
        "loop_nudges": nudges,
        "seconds": round(seconds, 2),
        **_trace(pick),
    }


async def _brief_case(
    case_id: str,
    brief: Any,
    *,
    stage: ResearchStage,
    model: ChatModel,
    retriever: Retriever,
    prompt: Any,
    effort: Effort | None,
    token: str,
    sink: MemoryEventSink,
) -> dict[str, Any]:
    run_id = f"eval-{token}-{case_id}"
    started = time.monotonic()
    fixed: ResearchResult = await stage.research(brief, run_id=run_id)
    fixed_seconds = time.monotonic() - started
    started = time.monotonic()
    pick = await run_research_agent(
        model,
        retriever,
        prompt.render(
            brief=brief_view(brief),
            references=False,
            max_kept=MAX_KEPT,
            max_searches=MAX_SEARCHES,
            max_reference_searches=MAX_REFERENCE_SEARCHES,
        ),
        run_id=run_id,
        effort=effort,
        context_sinks=[sink],
    )
    agent = await stage.complete(run_id, pick, research_queries(brief))
    agent_seconds = time.monotonic() - started
    info: AgentResearch | None = agent.agent
    assert info is not None
    fixed_ids = [p.chunk_id for p in fixed.passages]
    agent_ids = [p.chunk_id for p in agent.passages]
    kept_ids = [k.passage.chunk_id for k in pick.kept]
    cleared, nudges = _counts(sink.events, run_id)
    return {
        "id": case_id,
        "part": "B",
        "request": brief.request,
        "fixed_ids": fixed_ids,
        "agent_ids": kept_ids,
        "handed_on_ids": agent_ids,
        "fixed_passages": len(fixed_ids),
        "agent_passages": len(agent_ids),
        "overlap": sum(1 for c in agent_ids if c in set(fixed_ids)),
        "topped_up": info.topped_up > 0,
        "topped_up_passages": info.topped_up,
        "context_cleared": cleared,
        "loop_nudges": nudges,
        "fixed_seconds": round(fixed_seconds, 2),
        "agent_seconds": round(agent_seconds, 2),
        "added_seconds": round(agent_seconds - fixed_seconds, 2),
        **_trace(pick),
    }


async def run_research_eval(
    model: ChatModel,
    retriever: Retriever,
    *,
    questions: RetrievalDataset,
    documents: Sequence[Document],
    briefs: BriefDataset,
    model_label: str,
    retrieval_label: str,
    effort: Effort | None = None,
    prompts: PromptSource | None = None,
    limit: int | None = None,
) -> EvalReport:
    """Parts A and B (module docstring) on ``model`` with ``retriever`` (the library
    index; neither dataset has reference files). ``documents``: the corpus the labels
    refer to. ``limit``: only the first ``limit`` questions and briefs (a smoke run; the
    rule's thresholds are stated for 32 and 21)."""
    started = datetime.now(UTC)
    source = prompts if prompts is not None else FilePromptSource(PROMPT_DIR)
    question_prompt = source.get(QUESTION_PROMPT)
    agent_prompt = source.get(AGENT_PROMPT)
    resolved = resolve_evidence(questions, documents)[:limit]
    texts = {d.source_id: d.text for d in documents}
    token = new_id()[:8]
    sink = MemoryEventSink(include_deltas=False)
    a_cases = [
        await _question_case(
            q,
            model=model,
            retriever=retriever,
            texts=texts,
            prompt=question_prompt,
            effort=effort,
            token=token,
            sink=sink,
        )
        for q in resolved
    ]
    stage = ResearchStage(retriever)
    chosen = sorted(briefs.cases, key=lambda c: c.id)[:limit]
    b_cases = [
        await _brief_case(
            case.id,
            case_brief(case),
            stage=stage,
            model=model,
            retriever=retriever,
            prompt=agent_prompt,
            effort=effort,
            token=token,
            sink=sink,
        )
        for case in chosen
    ]
    stamp = {
        "date": started.strftime("%Y-%m-%d %H:%M UTC"),
        "datasets": (
            f"A: {questions.dataset}@v{questions.version} ({len(a_cases)} labelled questions); "
            f"B: {briefs.label} ({len(b_cases)} ground-truth briefs, no reference files)"
        ),
        "model": model_label,
        "effort": effort or "model default",
        "sampling": "temperature 0, no seed, one sample per case",
        "retrieval": retrieval_label,
        "prompts": [
            f"{question_prompt.name}@{question_prompt.version}",
            f"{agent_prompt.name}@{agent_prompt.version}",
        ],
        "code": source_hash(RESEARCH_CODE),
    }
    return research_report(a_cases, b_cases, stamp)


# =========================================================================== report


def _p50(values: Sequence[float]) -> float:
    return statistics.median(values) if values else 0.0


def _loop_rows(label: str, m: Mapping[str, Any]) -> list[str]:
    return [
        label,
        f"{m['a_later_kept']}/{m['a_kept']}",
        f"{m['b_searched_again']}/{m['runs']}",
        f"{m['c_not_in_fixed']}/{m['c_agent_passages']}",
        f"{m['d_searches_mean']:.2f} ({_spread(m['d_searches'])})",
        f"{m['d_completed']}/{m['runs']}",
        f"{m['d_max_turns']}/{m['runs']}",
        f"{m['d_search_cap_hit']}/{m['runs']}",
    ]


def _spread(counts: Mapping[int, int]) -> str:
    return ", ".join(f"{k}: {v}" for k, v in counts.items())


def _ids(ids: Sequence[str]) -> str:
    return ", ".join(ids) or "-"


def research_report(
    a_cases: Sequence[dict[str, Any]], b_cases: Sequence[dict[str, Any]], stamp: dict[str, Any]
) -> EvalReport:
    """The report on the per-case records of A and B (see the module docstring)."""
    clauses = default_rule(a_cases, b_cases)
    passed = all(c.passed for c in clauses)
    nq, nb = len(a_cases), len(b_cases)
    kept_some = [q for q in a_cases if q["n"] >= 1]
    tables = [
        Table(
            "The default rule (fixed before the run)",
            ["clause", "data", "rule", "agent", "fixed / limit", "result"],
            [c.row() for c in clauses],
            note=f"{HEADER_CAVEAT} All clauses must pass; a tie passes. "
            f"Overall: {'PASS' if passed else 'FAIL'}.",
        ),
        Table(
            f"A. Labelled questions ({nq})",
            ["measure", "agent", "fixed"],
            [
                ["questions where the agent kept >= 1 passage", f"{len(kept_some)}/{nq}", "-"],
                ["questions where the agent kept nothing", f"{nq - len(kept_some)}/{nq}", "-"],
                ["passages kept per question (mean)", f"{_mean(q['n'] for q in a_cases):.2f}", "-"],
                [
                    f"precision@n, matched n (mean over the {len(kept_some)} with n >= 1)",
                    f"{_mean(q['precision'] for q in kept_some):.3f}",
                    f"{_mean(q['fixed_precision'] for q in kept_some):.3f}",
                ],
                [
                    f"span recall@n, matched n (mean over the {len(kept_some)})",
                    f"{_mean(q['recall'] for q in kept_some):.3f}",
                    f"{_mean(q['fixed_recall'] for q in kept_some):.3f}",
                ],
                [
                    "questions with >= 1 hit in what is handed on (agent: kept + top-up; "
                    "fixed: top 4)",
                    f"{sum(q['production_hit'] for q in a_cases)}/{nq}",
                    f"{sum(q['fixed4_hit'] for q in a_cases)}/{nq}",
                ],
                [
                    "runs where the top-up was used",
                    f"{sum(q['topped_up'] for q in a_cases)}/{nq}",
                    "-",
                ],
            ],
            note="Matched: the fixed search's first n passages, n = what the agent kept. "
            "Precision@n: passages that hit a labelled span, of n; span recall@n: spans hit, "
            "of the question's spans.",
        ),
    ]
    stops = Counter(b["stop_reason"] for b in b_cases)
    added_s = [b["added_seconds"] for b in b_cases]
    tokens = [b["input_tokens"] + b["output_tokens"] for b in b_cases]
    tables.append(
        Table(
            f"B. The research stage on the briefs ({nb})",
            ["measure", "agent mode", "fixed mode"],
            [
                [
                    "passages handed on (mean)",
                    f"{_mean(b['agent_passages'] for b in b_cases):.2f}",
                    f"{_mean(b['fixed_passages'] for b in b_cases):.2f}",
                ],
                [
                    "of those, also in the fixed set",
                    f"{sum(b['overlap'] for b in b_cases)}/"
                    f"{sum(b['agent_passages'] for b in b_cases)}",
                    "-",
                ],
                [
                    "runs where the top-up was used",
                    f"{sum(b['topped_up'] for b in b_cases)}/{nb}",
                    "-",
                ],
                [
                    "runs that ended in a failure stop",
                    f"{sum(b['stop_reason'] in FAILURE_STOPS for b in b_cases)}/{nb}",
                    "-",
                ],
                ["stop reasons", ", ".join(f"{k}: {v}" for k, v in sorted(stops.items())), "-"],
                [
                    "context clearings (runs with one)",
                    f"{sum(b['context_cleared'] > 0 for b in b_cases)}/{nb}",
                    "-",
                ],
                [
                    "loop nudges (runs with one)",
                    f"{sum(b['loop_nudges'] > 0 for b in b_cases)}/{nb}",
                    "-",
                ],
                [
                    "seconds per brief (p50)",
                    f"{_p50([b['agent_seconds'] for b in b_cases]):.1f}",
                    f"{_p50([b['fixed_seconds'] for b in b_cases]):.1f}",
                ],
                ["added seconds per brief (p50)", f"{_p50(added_s):.1f}", "-"],
                ["tokens per brief (p50, input + output)", f"{_p50(tokens):.0f}", "0"],
            ],
            note="No relevance labels: B describes what the agent did, not whether its "
            "passages are better. Failure stops: " + ", ".join(sorted(FAILURE_STOPS)) + ".",
        )
    )
    a_loop, b_loop = loop_metrics(a_cases), loop_metrics(b_cases)
    tables.append(
        Table(
            "Did the loop decide anything? (reported, not part of the rule)",
            [
                "part",
                "(a) kept, first shown by a later search",
                "(b) searched again after keeping nothing from a search",
                "(c) agent passages not in the fixed set",
                "(d) searches per run (mean; distribution)",
                "(d) stopped by its own choice",
                "(d) stopped at max_turns",
                "(d) hit a search cap",
            ],
            [_loop_rows(f"A ({nq})", a_loop), _loop_rows(f"B ({nb})", b_loop)],
            note=f"{LOOP_WORDING} (c): A against the fixed search's top 4, B against the fixed "
            "mode's passages.",
        )
    )
    tables.append(
        Table(
            "A. Per question",
            [
                "id",
                "n",
                "P agent",
                "P fixed",
                "R agent",
                "R fixed",
                "handed on hit",
                "top-up",
                "stop",
                "searches",
            ],
            [
                [
                    q["id"],
                    str(q["n"]),
                    f"{q['precision']:.2f}",
                    f"{q['fixed_precision']:.2f}",
                    f"{q['recall']:.2f}",
                    f"{q['fixed_recall']:.2f}",
                    "yes" if q["production_hit"] else "no",
                    "yes" if q["topped_up"] else "no",
                    q["stop_reason"],
                    "; ".join(s["query"] for s in q["searches"]) or "-",
                ]
                for q in a_cases
            ],
        )
    )
    tables.append(
        Table(
            "B. Per brief",
            [
                "id",
                "fixed passages",
                "agent passages (handed on)",
                "kept, with the agent's reasons",
                "top-up",
                "stop",
                "searches",
            ],
            [
                [
                    b["id"],
                    _ids(b["fixed_ids"]),
                    _ids(b["handed_on_ids"]),
                    "; ".join(f"{k['chunk_id']}: {k['reason']}" for k in b["kept"]) or "-",
                    str(b["topped_up_passages"]),
                    b["stop_reason"],
                    "; ".join(s["query"] for s in b["searches"]) or "-",
                ]
                for b in b_cases
            ],
        )
    )
    summary = {
        "rule": {
            c.name: {"agent": c.agent, "against": c.against, "passed": c.passed} for c in clauses
        },
        "rule_passed": passed,
        "questions": nq,
        "briefs": nb,
        "loop": {"A": a_loop, "B": b_loop},
        "b_added_seconds_p50": _p50(added_s),
        "b_tokens_p50": _p50(tokens),
    }
    subject = str(stamp.get("model") or "unknown")
    return EvalReport(
        eval="research",
        title=f"Research agent vs fixed searches: {subject}",
        subject=subject,
        stamp=stamp,
        tables=tables,
        summary=summary,
        cases=[*a_cases, *b_cases],
        notes=[HEADER_CAVEAT, *CAVEATS, LOOP_WORDING],
    )
