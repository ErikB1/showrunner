"""The stage suite: ``showrunner eval --suite stage --tier cheap``.

The Layer-2 stage evals that need only a language model (interview, script rubric +
faithfulness, storyboard continuity) on a fixed, versioned subset of the brief dataset
(``evals/datasets/stage-subset.yaml``), written as one results table
(:mod:`evals.results`) that the CI gate (:mod:`evals.gate`) compares with the baseline.

Modes, per eval
---------------
``replay`` (the default; CI)
    Every model call is answered from the eval's cassette
    (``evals/cassettes/stage-cheap/<eval>.json``): the real adapter, retry stack, ledger
    and stages run, over an HTTP transport (:class:`kit.testing.CassetteTransport`,
    ``match="keyed"``) that never touches the network. Same cassettes, same scores; no
    model, no key, no cost. The script eval's retrieval is replayed too: the passages each
    search returned at recording time are kept in the cassette (``meta.retrieval``), so
    no embedding model, reranker or database is needed.
``record`` (``--record [--only EVAL]``)
    Runs live on the local model (default ``ollama/qwen3:8b``) and writes the cassettes;
    evals not named by ``--only`` are replayed. The script eval needs the real retriever
    (``uv sync --extra ml`` and the Postgres index at ``SHOWRUNNER_DATABASE_URL``).
``live`` (``--live --model provider[/model]``; the CI tag job)
    Runs live and writes no cassette.

Matching and a changed prompt
-----------------------------
A cassette answers a request only if it holds an equal one (method, URL, body: the whole
prompt, the schema and the settings), wherever it is in the file, so concurrent calls
(the storyboard's per-scene fan-out) replay in any order. A changed prompt therefore
cannot be answered from an old cassette. The cassette's ``meta.prompts`` records the
version (content hash) of every prompt the eval uses; before a replay these are compared
with the prompt files, and a difference stops the replay (:class:`PromptChangedError`)
naming each prompt, its recorded and current version, and the command that re-records
that eval. After re-recording, ``showrunner gate`` compares the new scores with the
baseline. A request that is not in the cassette although no prompt changed (stage code,
schemas, the subset or the storyboard's input scripts changed) stops the run the same
way after the eval (:class:`ReplayError`), with the first missing request; so do
recorded calls that were never requested.
"""

from __future__ import annotations

import os
import sys
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, cast

import httpx2
import yaml
from pydantic import BaseModel, ConfigDict

from evals.datasets import BRIEFS_PATH, DATASET_DIR, BriefCase, BriefDataset, load_briefs
from evals.interview import run_interview_eval
from evals.report import REPORTS_DIR, ROOT, EvalReport, source_hash, write_report
from evals.results import GATHERED, Metric, SuiteResults, gather_reports
from evals.script import ScriptRuns, faithfulness_report, script_rubric_report
from evals.storyboard import DEFAULT_SCRIPTS, StoryboardRun, load_scripts, run_storyboard_eval
from kit.llm.adapters.base import ChatModel
from kit.llm.factory import CHEAP, PROVIDERS, ModelRef, ModelSetup, build_model
from kit.llm.ledger import Ledger
from kit.llm.retry import RetryPolicy
from kit.llm.types import Effort
from kit.prompts import FilePromptSource
from kit.testing.cassettes import Cassette, CassetteError, CassetteMismatch, CassetteTransport
from studio.rag import Citation, Passage, Retriever, SearchFilter
from studio.rag.store import ChunkIndex
from studio.stages import interview as interview_stage
from studio.stages import plot as plot_stage
from studio.stages import research as research_stage
from studio.stages import script as script_stage
from studio.stages import storyboard as storyboard_stage

__all__ = [
    "CASSETTE_DIR",
    "RESULTS_DIR",
    "SUBSET_PATH",
    "SUITE_EVALS",
    "PromptChangedError",
    "RecordedRetriever",
    "RecordingRetriever",
    "ReplayError",
    "Subset",
    "load_subset",
    "prompt_versions",
    "record_command",
    "run_suite",
]

SUITE = "stage"
TIER = CHEAP
SUITE_EVALS: tuple[str, ...] = ("interview", "script", "storyboard")
SUBSET_PATH = DATASET_DIR / "stage-subset.yaml"
CASSETTE_DIR = ROOT / "evals" / "cassettes" / "stage-cheap"
RESULTS_DIR = ROOT / "evals" / "results"
REPLAY_KEY = "replay-no-key"
"""Placeholder API key for replays: the cassette transport sends nothing anywhere."""

PROMPTS: Mapping[str, tuple[tuple[Path, str], ...]] = {
    "interview": tuple(
        (interview_stage.PROMPT_DIR, n)
        for n in (
            interview_stage.EXTRACT_PROMPT,
            interview_stage.QUESTION_PROMPT,
            interview_stage.DEFAULT_PROMPT,
            interview_stage.FIELDS_PROMPT,
        )
    ),
    "script": (
        (research_stage.PROMPT_DIR, research_stage.AGENT_PROMPT),
        (plot_stage.PROMPT_DIR, plot_stage.OUTLINE_PROMPT),
        (script_stage.PROMPT_DIR, script_stage.WRITE_PROMPT),
        (script_stage.PROMPT_DIR, script_stage.CRITIC_PROMPT),
        (script_stage.PROMPT_DIR, script_stage.RUBRIC_PROMPT),
    ),
    "storyboard": (
        (storyboard_stage.PROMPT_DIR, storyboard_stage.BIBLE_PROMPT),
        (storyboard_stage.PROMPT_DIR, storyboard_stage.SHOTS_PROMPT),
    ),
}
"""The prompt files each eval's requests are rendered from (includes are covered by the
versions)."""

SUITE_CODE = (
    "evals/*.py",
    "evals/datasets/*.yaml",
    "studio/stages/*.py",
    "studio/schemas.py",
    "studio/rag/*.py",
    "studio/prompts/*/*.j2",
    "kit/*/*.py",
    "kit/*/*/*.py",
)
"""The code the suite's numbers depend on (its hash is the results table's code stamp)."""

EvalMode = Literal["replay", "record", "live"]


class ReplayError(RuntimeError):
    """A replay cannot answer the eval's calls from its cassette (message: why, and the
    command that re-records it)."""


class PromptChangedError(ReplayError):
    """A prompt's version differs from the one the cassette was recorded with."""


def record_command(name: str) -> str:
    extra = " --extra ml" if name == "script" else ""
    return f"uv run{extra} showrunner eval --suite stage --tier cheap --record --only {name}"


# =========================================================================== subset


class Subset(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    subset: str
    version: int
    dataset: str
    """The dataset label the ids belong to (``interview-briefs@v2``)."""
    interview: Literal["all"] | tuple[str, ...]
    script: tuple[str, ...]
    storyboard: tuple[str, ...]

    @property
    def label(self) -> str:
        return f"{self.subset}@v{self.version}"

    def ids(self, name: str, dataset: BriefDataset) -> list[str]:
        chosen = getattr(self, name)
        if chosen == "all":
            return sorted(c.id for c in dataset.cases)
        return list(chosen)


def load_subset(path: Path = SUBSET_PATH, dataset: BriefDataset | None = None) -> Subset:
    """The subset at ``path``; with ``dataset``, checked against it (its label and ids)."""
    subset = Subset.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    if dataset is not None:
        if subset.dataset != dataset.label:
            raise ValueError(
                f"{path} is a subset of {subset.dataset}, the dataset is {dataset.label}: "
                "update the subset, re-record the cassettes and the baseline"
            )
        known = {c.id for c in dataset.cases}
        for name in SUITE_EVALS:
            unknown = [i for i in subset.ids(name, dataset) if i not in known]
            if unknown:
                raise ValueError(f"{path}: {name} names unknown cases {unknown}")
    return subset


def prompt_versions(name: str) -> dict[str, str]:
    """``{prompt name: version}`` of the prompt files eval ``name`` uses, as they are now."""
    sources: dict[Path, FilePromptSource] = {}
    out = {}
    for directory, prompt in PROMPTS[name]:
        source = sources.setdefault(directory, FilePromptSource(directory))
        out[prompt] = source.get(prompt).version
    return out


def check_prompts(name: str, meta: Mapping[str, Any], path: Path) -> None:
    """Raise :class:`PromptChangedError` if a prompt of eval ``name`` is not at the version
    the cassette at ``path`` was recorded with."""
    recorded = cast("dict[str, str]", meta.get("prompts") or {})
    current = prompt_versions(name)
    changed = [
        f"  {p}: recorded @{recorded.get(p, '(none)')}, the prompt file is now @{v}"
        for p, v in current.items()
        if recorded.get(p) != v
    ]
    if changed:
        raise PromptChangedError(
            f"{_rel(path)} was recorded with other prompt versions than the prompt files "
            "have now:\n" + "\n".join(changed) + "\nA changed prompt cannot be answered from "
            "the old recording. Re-record this eval on the local model, then compare the "
            f"new scores with the baseline:\n  {record_command(name)}\n  uv run showrunner gate"
        )


def _check_all_prompts(names: Sequence[str], cassette_dir: Path) -> None:
    """:func:`check_prompts` for every eval to be replayed, before any runs: one
    :class:`PromptChangedError` naming every changed prompt of every eval (a cassette that
    is missing or unreadable is reported when its eval runs)."""
    problems: list[str] = []
    stale: list[str] = []
    for name in names:
        path = cassette_dir / f"{name}.json"
        try:
            meta = Cassette.load(path).meta or {}
        except (CassetteError, OSError, ValueError):
            continue
        try:
            check_prompts(name, meta, path)
        except PromptChangedError as exc:
            problems.append(str(exc))
            stale.append(name)
    if not problems:
        return
    if len(stale) > 1:
        only = " ".join(f"--only {n}" for n in stale)
        extra = " --extra ml" if "script" in stale else ""
        problems.append(
            f"Or all {len(stale)} at once:\n  uv run{extra} showrunner eval --suite stage "
            f"--tier cheap --record {only}\n  uv run showrunner gate"
        )
    raise PromptChangedError("\n\n".join(problems))


def _rel(path: Path) -> str:
    p = path.resolve()
    return p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p)


# =========================================================================== retrieval


def _filter_json(filters: SearchFilter | None) -> dict[str, Any] | None:
    if filters is None:
        return None
    ids = list(filters.source_ids) if filters.source_ids is not None else None
    return {"user_supplied": filters.user_supplied, "source_ids": ids}


def _search_key(query: str, k: int, filters: SearchFilter | None) -> str:
    import json

    return json.dumps([query, k, _filter_json(filters)], sort_keys=True)


def _passage_json(p: Passage) -> dict[str, Any]:
    return asdict(p)


def _passage(data: Mapping[str, Any]) -> Passage:
    return Passage(**{**data, "citation": Citation(**data["citation"])})


@dataclass
class RecordingRetriever(Retriever):
    """The real retriever, keeping every search and its passages (:meth:`recorded`)."""

    searches: dict[str, dict[str, Any]] = field(default_factory=dict)

    async def search(
        self, query: str, *, k: int = 5, filters: SearchFilter | None = None
    ) -> list[Passage]:
        found = await super().search(query, k=k, filters=filters)
        self.searches[_search_key(query, k, filters)] = {
            "query": query,
            "k": k,
            "filters": _filter_json(filters),
            "passages": [_passage_json(p) for p in found],
        }
        return found

    def recorded(self) -> list[dict[str, Any]]:
        return [self.searches[key] for key in sorted(self.searches)]


class RecordedRetriever(Retriever):
    """Answers each search with the passages it returned at recording time; a search that
    was not recorded raises :class:`ReplayError`. It has no index or reranker: nothing but
    :meth:`search` is used by the research stage."""

    def __init__(self, searches: Sequence[Mapping[str, Any]]) -> None:
        super().__init__(index=cast("ChunkIndex", None), reranker=None)
        self.answers: dict[str, list[Passage]] = {}
        for s in searches:
            f = s.get("filters")
            filters = (
                None
                if f is None
                else SearchFilter(
                    user_supplied=f.get("user_supplied"),
                    source_ids=tuple(f["source_ids"]) if f.get("source_ids") is not None else None,
                )
            )
            self.answers[_search_key(s["query"], s["k"], filters)] = [
                _passage(p) for p in s["passages"]
            ]

    async def search(
        self, query: str, *, k: int = 5, filters: SearchFilter | None = None
    ) -> list[Passage]:
        try:
            return list(self.answers[_search_key(query, k, filters)])
        except KeyError:
            raise ReplayError(
                f"the search {query!r} (k={k}, {_filter_json(filters)}) is not in the script "
                f"cassette's recorded retrieval; re-record:\n  {record_command('script')}"
            ) from None


# =========================================================================== running


@dataclass
class _Ctx:
    dataset: BriefDataset
    subset: Subset
    cassette_dir: Path
    reports_dir: Path | None
    echo: Callable[[str], None]
    stack: AsyncExitStack


@dataclass
class _Model:
    model: ChatModel
    ledger: Ledger
    label: str
    effort: Effort | None
    meta: dict[str, Any]
    """Replay: the cassette's meta. Record: the meta to write (filled by the eval)."""
    transport: CassetteTransport | None


def _effort_for(ref: ModelRef) -> Effort | None:
    spec = PROVIDERS.get(ref.provider)
    return "none" if spec is not None and spec.local else None


def _base_url(ref: ModelRef) -> str | None:
    spec = PROVIDERS[ref.provider]
    return (os.environ.get(spec.base_url_env) if spec.base_url_env else None) or (
        spec.default_base_url
    )


@asynccontextmanager
async def _model_for(name: str, how: EvalMode, ref: ModelRef, ctx: _Ctx) -> AsyncIterator[_Model]:
    path = ctx.cassette_dir / f"{name}.json"
    transport: CassetteTransport | None = None
    setup: ModelSetup
    if how == "replay":
        if not path.exists():
            raise ReplayError(
                f"the {name} eval has no cassette ({_rel(path)}). Record it on the local "
                f"model:\n  {record_command(name)}"
            )
        try:
            transport = CassetteTransport(path, mode="replay", match="keyed")
        except CassetteError as exc:
            raise ReplayError(f"{exc}\nRecord it:\n  {record_command(name)}") from None
        meta = dict(transport.cassette.meta or {})
        check_prompts(name, meta, path)
        ref = ModelRef.parse(str(meta["model"]))
        effort = cast("Effort | None", meta.get("effort"))
        base = meta.get("base_url")
        setup = build_model(
            ref,
            http_client=httpx2.AsyncClient(transport=transport),
            api_keys={ref.provider: REPLAY_KEY},
            base_urls={ref.provider: str(base)} if base else None,
            # the same attempts as when recording (a recorded error replays as one), no waits
            retry=RetryPolicy(base_delay=0.0),
            env={},
        )
    else:
        ref = ref.resolve(TIER)
        effort = _effort_for(ref)
        meta = {
            "suite": f"{SUITE}-{TIER}",
            "eval": name,
            "model": str(ref),
            "effort": effort,
            "base_url": _base_url(ref),
            "dataset": ctx.dataset.label,
            "subset": ctx.subset.label,
            "prompts": prompt_versions(name),
        }
        if how == "record":
            transport = CassetteTransport(
                path,
                mode="record",
                match="keyed",
                provider=ref.provider,
                scenario=f"{SUITE}-{TIER}/{name}",
            )
            setup = build_model(ref, http_client=httpx2.AsyncClient(transport=transport))
        else:
            setup = build_model(ref)
    try:
        yield _Model(setup.model, setup.ledger, str(ref), effort, meta, transport)
    except CassetteMismatch as exc:
        # The adapter lets the transport's mismatch through: the replay stops at the first
        # request that is not in the cassette.
        if how != "replay":
            raise
        raise ReplayError(_not_recorded(name, path, exc, 1)) from None
    finally:
        await setup.close()
    if transport is None:
        return
    if how == "replay":
        if transport.failures:  # a mismatch something above the transport swallowed
            raise ReplayError(
                _not_recorded(name, path, transport.failures[0], len(transport.failures))
            )
        try:
            transport.finish()
        except CassetteMismatch as exc:
            raise ReplayError(
                f"{exc}\nThe {name} eval made fewer calls than were recorded; re-record it:\n"
                f"  {record_command(name)}"
            ) from None
    else:
        transport.cassette.meta = meta
        transport.finish()
        ctx.echo(f"recorded {_rel(path)} ({path.stat().st_size / 1024:.0f} KiB)")


def _not_recorded(name: str, path: Path, first: Exception, count: int) -> str:
    lines = str(first).splitlines()
    return (
        f"{_rel(path)}: {count} request(s) of the {name} eval not in the cassette, although "
        "every prompt is at its recorded version: something else that shapes the requests "
        "changed (stage code, schemas, the subset, the storyboard's input scripts). The "
        "first:\n  " + "\n  ".join(lines[:12]) + "\n  ...\n"
        f"Re-record it, then compare with the baseline:\n  {record_command(name)}\n"
        "  uv run showrunner gate"
    )


async def _interview(m: _Model, ctx: _Ctx, how: EvalMode) -> list[EvalReport]:
    ids = set(ctx.subset.ids("interview", ctx.dataset))
    cases: list[BriefCase] = [
        c for c in sorted(ctx.dataset.cases, key=lambda c: c.id) if c.id in ids
    ]
    report = await run_interview_eval(
        m.model, m.ledger, dataset=ctx.dataset, model_label=m.label, effort=m.effort, cases=cases
    )
    return [report]


async def _real_retriever(ctx: _Ctx) -> tuple[RecordingRetriever, str]:
    """The real retrieval stack (``ml`` extra, Postgres), recording its searches."""
    from studio.rag import (
        CrossEncoderReranker,
        SentenceTransformerEmbedder,
        load_corpus,
        open_store,
    )

    embedder = SentenceTransformerEmbedder()
    reranker = CrossEncoderReranker()
    store = await ctx.stack.enter_async_context(open_store(embedder))
    await store.ingest(load_corpus())
    label = (
        f"{embedder.name} + {getattr(reranker, 'name', type(reranker).__name__)}, "
        "Postgres schema 'rag' (SHOWRUNNER_DATABASE_URL)"
    )
    return RecordingRetriever(store, reranker), label


async def _script(m: _Model, ctx: _Ctx, how: EvalMode) -> list[EvalReport]:
    recording: RecordingRetriever | None = None
    if how == "replay":
        retrieval = m.meta.get("retrieval") or {}
        retriever: Retriever = RecordedRetriever(retrieval.get("searches") or [])
        label = f"{retrieval.get('label')} (replayed: the passages recorded with the cassette)"
    else:
        recording, label = await _real_retriever(ctx)
        retriever = recording
    runs = ScriptRuns(
        model=m.model,
        ledger=m.ledger,
        retriever=retriever,
        dataset=ctx.dataset,
        model_label=m.label,
        effort=m.effort,
        retrieval_label=label,
        ids=ctx.subset.ids("script", ctx.dataset),
        subset_label=ctx.subset.label,
    )
    reports = [await script_rubric_report(runs), await faithfulness_report(runs)]
    if recording is not None:
        m.meta["retrieval"] = {"label": label, "searches": recording.recorded()}
    m.meta["criteria"] = [list(c) for c in runs.criteria]
    return reports


async def _storyboard(m: _Model, ctx: _Ctx, how: EvalMode) -> list[EvalReport]:
    report = await run_storyboard_eval(
        StoryboardRun(
            model=m.model,
            ledger=m.ledger,
            dataset=ctx.dataset,
            model_label=m.label,
            effort=m.effort,
            scripts_path=DEFAULT_SCRIPTS,
            ids=ctx.subset.ids("storyboard", ctx.dataset),
            subset_label=ctx.subset.label,
        )
    )
    return [report]


_RUNNERS = {"interview": _interview, "script": _script, "storyboard": _storyboard}


# =========================================================================== metrics


def _interview_metrics(r: EvalReport) -> list[Metric]:
    s = r.summary
    return [
        Metric(
            "interview",
            "interview.valid_brief",
            "valid brief reached",
            s["valid_brief"],
            s["cases"],
        ),
        Metric(
            "interview",
            "interview.fields_matched",
            "brief fields matching the ground truth (cases x 8 fields)",
            s["fields_matched"],
            s["fields_total"],
        ),
        Metric(
            "interview",
            "interview.all_fields",
            "cases with all 8 fields matching",
            s["cases_all_fields_matched"],
            s["cases"],
        ),
        Metric(
            "interview",
            "interview.questions_over_ideal",
            "questions beyond the ideal count (sum over cases), of the ideal count",
            s["questions_over_ideal"],
            s["ideal_questions"],
            higher_is_better=False,
        ),
        Metric(
            "interview",
            "interview.unnecessary_questions",
            "unnecessary questions (field already given), of the questions asked",
            s["unnecessary_questions"],
            s["questions"],
            higher_is_better=False,
            fixed_denominator=False,
        ),
        Metric(
            "interview",
            "interview.errors",
            "model-call errors (case ended early)",
            s["errors"],
            s["cases"],
            higher_is_better=False,
            gated=False,
        ),
    ]


def _script_metrics(r: EvalReport, criteria: Sequence[Sequence[str]]) -> list[Metric]:
    cases = r.cases
    n = len(cases)
    done = [c for c in cases if c["failed_stage"] is None]
    code = [name for name, judge in criteria if judge == "code"]
    model = [name for name, judge in criteria if judge == "model"]
    rounds = [rr for c in done for rr in c["round_records"]]

    def passed_offered(criterion: str) -> int:
        return sum(
            any(s["criterion"] == criterion and s["passed"] for s in c["best_scores"]) for c in done
        )

    def judged_offered(criterion: str) -> int:
        return sum(any(s["criterion"] == criterion for s in c["best_scores"]) for c in done)

    out = [
        Metric("script", "script.offered", "a script was offered for approval", len(done), n),
        Metric(
            "script",
            "script.accepted",
            "writer/critic loop accepted a script (needs the critic's uncalibrated pass)",
            sum(c["outcome"] == "accepted" for c in cases),
            n,
            gated=False,
        ),
        Metric(
            "script",
            "script.round1_code_pass",
            "first draft passed every code check (before any feedback), of the cases",
            sum(not (set(c["round_records"][0]["failed"]) & set(code)) for c in done),
            n,
        ),
        Metric(
            "script",
            "script.round1_code_checks",
            "first-draft code checks passed (before any feedback), of cases x code criteria",
            sum(len(set(code) - set(c["round_records"][0]["failed"])) for c in done),
            n * len(code),
        ),
        Metric(
            "script",
            "script.code_rejected_rounds",
            "writer/critic rounds rejected by a code check, of all rounds",
            sum(bool(set(rr["failed"]) & set(code)) for rr in rounds),
            len(rounds),
            higher_is_better=False,
            fixed_denominator=False,
        ),
    ]
    out += [
        Metric(
            "script",
            f"script.{name}",
            f"offered script passes '{name}' (code check), of the cases",
            passed_offered(name),
            n,
        )
        for name in code
    ]
    out += [
        Metric(
            "script",
            f"script.critic_{name}",
            f"offered script passes '{name}' (critic model, uncalibrated), of those judged",
            passed_offered(name),
            judged_offered(name),
            gated=False,
            fixed_denominator=False,
        )
        for name in model
    ]
    return out


def _faithfulness_metrics(r: EvalReport) -> list[Metric]:
    t = r.summary["citations"]
    return [
        Metric(
            "faithfulness",
            "faithfulness.citation_validity",
            "cited numbers that are passages retrieved for the run (true by construction)",
            t["citations_valid"],
            t["citations"],
            gated=False,
            fixed_denominator=False,
        ),
        Metric(
            "faithfulness",
            "faithfulness.scenes_cited",
            "scenes with at least one citation, of the offered scripts' scenes",
            t["scenes_cited"],
            t["scenes"],
            fixed_denominator=False,
        ),
        Metric(
            "faithfulness",
            "faithfulness.retrieved_cited",
            "retrieved passages cited by the script",
            t["retrieved_cited"],
            t["retrieved"],
            gated=False,
            fixed_denominator=False,
        ),
    ]


def _storyboard_metrics(r: EvalReport) -> list[Metric]:
    s = r.summary
    n = s["with_script"]
    scenes = sum(int(c["scenes"]) for c in r.cases)

    def clean(which: int) -> int:
        """Scenes without a continuity problem in round 1 (``0``) or the offered round
        (``-1``); a failed storyboard counts none."""
        return sum(
            int(c["scenes"]) - sum(1 for found in c["round_problems"][which].values() if found)
            for c in r.cases
            if c.get("failed") is None and c.get("round_problems")
        )

    return [
        Metric(
            "storyboard",
            "storyboard.offered",
            "a storyboard was offered for approval",
            s["offered"],
            n,
        ),
        Metric(
            "storyboard",
            "storyboard.continuity_first",
            "continuity passed in round 1 (before validator feedback), of the cases",
            s["passed_first"],
            n,
        ),
        Metric(
            "storyboard",
            "storyboard.continuity_final",
            "continuity passed on the offered storyboard (after feedback), of the cases",
            s["passed_final"],
            n,
        ),
        Metric(
            "storyboard",
            "storyboard.scenes_clean_first",
            "scenes without a continuity problem in round 1, of the scripts' scenes",
            clean(0),
            scenes,
        ),
        Metric(
            "storyboard",
            "storyboard.scenes_clean_final",
            "scenes without a continuity problem in the offered storyboard, of the scripts' scenes",
            clean(-1),
            scenes,
        ),
        Metric(
            "storyboard",
            "storyboard.duration_fit",
            "shot total within ±10% of the script, of the cases",
            s["duration_fit"],
            n,
        ),
    ]


def _calls_row(name: str, cases: Sequence[Mapping[str, Any]]) -> list[str]:
    calls = sum(int(c.get("ledger_calls") or 0) for c in cases)
    t_in = sum(int(c.get("input_tokens") or 0) for c in cases)
    t_out = sum(int(c.get("output_tokens") or 0) for c in cases)
    dollars = sum((Decimal(str(c.get("dollars") or 0)) for c in cases), start=Decimal(0))
    complete = all(c.get("cost_complete", True) for c in cases)
    shown = f"${dollars:.4f}" + ("" if complete else " (INCOMPLETE)")
    return [name, str(calls), f"{t_in:,} / {t_out:,}", shown]


# =========================================================================== the suite


async def run_suite(
    *,
    record: Sequence[str] = (),
    live: bool = False,
    model: str | None = None,
    evals: Sequence[str] = SUITE_EVALS,
    cassette_dir: Path = CASSETTE_DIR,
    subset_path: Path = SUBSET_PATH,
    briefs_path: Path = BRIEFS_PATH,
    reports_dir: Path | None = None,
    gathered_from: Path = REPORTS_DIR,
    echo: Callable[[str], None] = lambda line: print(line, file=sys.stderr),
) -> SuiteResults:
    """Run the suite; the results (write them with :func:`evals.results.write_results`).

    Every eval in ``evals`` is replayed from its cassette, except those in ``record``
    (run live on ``model`` and recorded) or all of them with ``live=True`` (run live, no
    cassette written). ``reports_dir``: also write each eval's full report there.
    Raises :class:`ReplayError` when a replay cannot be answered from its cassette.
    """
    unknown = [n for n in [*evals, *record] if n not in SUITE_EVALS]
    if unknown:
        raise ValueError(f"unknown evals {unknown}; the suite has {list(SUITE_EVALS)}")
    dataset = load_briefs(briefs_path)
    subset = load_subset(subset_path, dataset)
    ref = ModelRef.parse(model or "ollama")
    reports: dict[str, list[EvalReport]] = {}
    metas: dict[str, dict[str, Any]] = {}
    modes: dict[str, EvalMode] = {}
    dates: dict[str, str] = {}
    _check_all_prompts(
        [n for n in evals if not live and n not in record], cassette_dir
    )  # every changed prompt at once, before anything runs
    async with AsyncExitStack() as stack:
        ctx = _Ctx(dataset, subset, cassette_dir, reports_dir, echo, stack)
        for name in evals:
            how: EvalMode = "live" if live else "record" if name in record else "replay"
            modes[name] = how
            echo(f"{name}: {how}")
            async with _model_for(name, how, ref, ctx) as m:
                reports[name] = await _RUNNERS[name](m, ctx, how)
                metas[name] = m.meta
                if m.transport is not None and how == "replay":
                    dates[name] = str(m.transport.cassette.recorded_at or "undated")
                else:
                    dates[name] = datetime.now(UTC).strftime("%Y-%m-%d")
            if reports_dir is not None:
                for report in reports[name]:
                    md, _ = write_report(report, reports_dir)
                    echo(f"report: {md}")

    metrics: list[Metric] = []
    calls: list[list[str]] = []
    for name in evals:
        if name == "interview":
            metrics += _interview_metrics(reports[name][0])
        elif name == "script":
            rubric, faith = reports[name]
            metrics += _script_metrics(rubric, metas[name].get("criteria") or [])
            metrics += _faithfulness_metrics(faith)
        else:
            metrics += _storyboard_metrics(reports[name][0])
        calls.append(_calls_row(name, reports[name][0].cases))

    models = sorted(
        {f"{metas[n]['model']} (effort {metas[n].get('effort') or 'default'})" for n in evals}
    )
    prompts = sorted(f"{p}@{v}" for n in evals for p, v in prompt_versions(n).items())
    sizes = ", ".join(f"{n} {len(subset.ids(n, dataset))}" for n in evals)
    mode_text = {
        "replay": "replayed from its cassette (no model called, nothing sent)",
        "record": "run live and recorded into its cassette",
        "live": "run live (no cassette)",
    }
    stamp: dict[str, Any] = {
        "mode": [f"{n}: {mode_text[modes[n]]}" for n in evals],
        "model": models[0] if len(models) == 1 else models,
        "dataset": dataset.label,
        "subset": f"{subset.label} ({sizes} cases; evals/datasets/stage-subset.yaml)",
        "prompts": prompts,
        "code": source_hash(SUITE_CODE),
        "cassettes": [
            f"{_rel(cassette_dir / f'{n}.json')} "
            + (f"(recorded {dates[n]})" if modes[n] != "live" else "(not used)")
            for n in evals
        ],
    }
    if "script" in evals:
        stamp["retrieval"] = reports["script"][0].stamp.get("retrieval") or "-"
    if "storyboard" in evals:
        _, digest = load_scripts(DEFAULT_SCRIPTS)
        stamp["storyboard input"] = f"{_rel(DEFAULT_SCRIPTS)} (sha256:{digest})"
    return SuiteResults(
        suite=SUITE,
        tier=TIER,
        stamp=stamp,
        metrics=metrics,
        calls=calls,
        gathered=gather_reports(GATHERED, gathered_from),
    )
