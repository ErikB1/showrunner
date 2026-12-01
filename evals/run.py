"""Run stage evals and write their reports.

::

    # interview eval on a model ("provider" or "provider/model", as the CLI takes)
    uv run python -m evals.run interview --model ollama/qwen3:8b

    # retrieval eval with the local embedding + rerank models against the index in
    # SHOWRUNNER_DATABASE_URL (schema "rag"; needs the ``ml`` extra)
    uv run python -m evals.run retrieval

    uv run python -m evals.run interview retrieval --model ollama   # both

    # script rubric + faithfulness: research -> plot -> script per brief, run once and
    # shared by both reports (model + retrieval stack; --limit N: the first N briefs by id)
    uv run python -m evals.run script faithfulness --model ollama/qwen3:8b

    # storyboard continuity: the storyboard stage on each brief's approved script from a
    # script eval report (--scripts PATH; default: the committed qwen3:8b report)
    uv run python -m evals.run storyboard --model ollama/qwen3:8b [--limit N]

    # keyframes: the keyframes stage (FLUX.2 klein, local scorers, gate, revisions by the
    # model) on each brief's storyboard from a storyboard eval report (--storyboards PATH);
    # needs the media extra and the GPU; images cached under --images (default
    # runs/eval-images), jobs in Postgres when SHOWRUNNER_DATABASE_URL is set
    # (--max-seconds S: only briefs of at most S seconds; --per-duration K: the first K
    # cases of each brief length, a spread across lengths)
    python -m evals.run keyframes --model ollama/qwen3:8b --max-seconds 30 --per-duration 1

    # the scorer validation (evals/scoring.py; media extra, GPU)
    python -m evals.run scoring [--images DIR]

    # judge calibration and the learned judge on the hand labels of the keyframe
    # label set (evals/judges.py; no GPU, no model; refuses until labels exist)
    uv run python -m evals.run judges [--save-judge PATH]

    # the research agent against the fixed searches (evals/research.py): 32 labelled
    # questions and the 21 briefs, research only, on the rule fixed before the run (model +
    # retrieval stack; the retrieval models run on the CPU, the GPU stays with the model)
    uv run python -m evals.run research --model ollama/qwen3:8b

    # the security suite (evals/security.py): the injection cases offline on an obeying
    # scripted model (the hard properties), then live on --model (attack success rate;
    # the real retrieval stack, Postgres + ml extra); --offline: the offline half only
    uv run python -m evals.run security --model ollama/qwen3:8b [--through storyboard]
        [--cases s01-ref-direct,s13-mcp-direct] [--offline]

    # the cross-provider matrix (evals/matrix.py): a small fixed subset of the interview,
    # script and storyboard evals per provider; a provider without its key is "not run"
    uv run python -m evals.run matrix --providers ollama,anthropic,gemini,openai

    # cost and latency per finished short, from run folders (evals/latency.py): by
    # default the committed archive evals/datasets/finished-runs (the committed report);
    # other folders write latency-run-folders-<date>.md, never over the committed one
    uv run python -m evals.run latency [--runs DIR [DIR ...]]

    # the VLM judge on the keyframe label set (evals/vlm_judge.py) and the pairwise
    # comparison of keyframe pipeline versions with Bradley-Terry (evals/pairwise.py):
    # --vlm-run judges what has no stored verdict yet (media extra, GPU); without it, the
    # report from the stored verdicts (no model)
    python -m evals.run vlm-judge pairwise --vlm-run [--vlm-limit N]

Each eval writes ``evals/reports/<eval>-<subject>-<date>.md`` (stamp and tables) and a
``.json`` with the per-case results (:mod:`evals.report`), then prints the summary.

These are the full runs. The fixed subset that CI replays from cassettes, the results
table and the score gate are ``showrunner eval --suite stage --tier cheap`` and
``showrunner gate`` (:mod:`evals.suite`, :mod:`evals.results`, :mod:`evals.gate`).

Adding an eval: write ``async def run_x(resources) -> EvalReport`` and register it in
:data:`EVALS` with the resources it needs (a chat model, the retrieval stack, or both);
:func:`run_evals` builds nothing itself, :func:`main` builds only what the chosen evals
need.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast, get_args

from evals.datasets import BRIEFS_PATH, RETRIEVAL_PATH, load_briefs, load_retrieval_queries
from evals.interview import run_interview_eval
from evals.judges import LabelsUnusable, run_judges
from evals.keyframes import DEFAULT_STORYBOARDS, KeyframesRun, run_keyframes_eval
from evals.labels import LABELS_PATH
from evals.report import REPORTS_DIR, EvalReport, render_markdown, write_report
from evals.retrieval import run_retrieval_eval
from evals.script import ScriptRuns, faithfulness_report, script_rubric_report
from evals.storyboard import DEFAULT_SCRIPTS, StoryboardRun, run_storyboard_eval
from evals.vlm_judge import NoVerdicts
from kit.artifacts import FilesystemArtifactStore
from kit.llm.adapters.base import ChatModel
from kit.llm.factory import CHEAP, PROVIDERS, ConfigurationError, ModelRef, build_model
from kit.llm.ledger import Ledger
from kit.llm.pricing import PricingError
from kit.llm.types import Effort
from kit.runtime import DATABASE_URL_ENV
from studio.media import MemoryJobStore, open_job_store
from studio.rag import (
    ChunkIndex,
    CrossEncoderReranker,
    Document,
    Reranker,
    Retriever,
    SentenceTransformerEmbedder,
    load_corpus,
    open_store,
)
from studio.stages.keyframes import FluxImages

__all__ = ["EVALS", "EvalSpec", "Resources", "main", "run_evals"]


@dataclass
class Resources:
    """What the evals run against. Set the parts the chosen evals need."""

    model: ChatModel | None = None
    ledger: Ledger | None = None
    model_label: str = ""
    effort: Effort | None = None
    index: ChunkIndex | None = None
    reranker: Reranker | None = None
    embedder_name: str = ""
    index_label: str = ""
    documents: Sequence[Document] = field(default_factory=list)
    briefs_path: Path = BRIEFS_PATH
    retrieval_path: Path = RETRIEVAL_PATH
    limit: int | None = None
    """Evals over the brief dataset that take a subset: the first ``limit`` cases by id."""
    script_runs: ScriptRuns | None = None
    """The pipeline runs the script and faithfulness evals share (made on first use)."""
    scripts_path: Path = DEFAULT_SCRIPTS
    """The storyboard eval's input: a script eval report with each case's approved script."""
    storyboards_path: Path = DEFAULT_STORYBOARDS
    """The keyframes eval's input: a storyboard eval report with each case's storyboard."""
    max_seconds: int | None = None
    """Keyframes: leave out briefs longer than this many seconds."""
    per_duration: int | None = None
    """Keyframes: at most this many cases per brief duration (spread across lengths)."""
    compare: Path | None = None
    """Keyframes: an earlier keyframes report (.json) to compare this run with."""
    images_dir: Path = Path("runs/eval-images")
    """Media evals: where generated images are kept (content-addressed)."""
    model_ref: ModelRef | None = None
    keyframes: dict[str, Any] = field(default_factory=dict)
    """The keyframes eval's media stack (images, scorer, jobs, release_llm, ...)."""
    labels_path: Path = LABELS_PATH
    """Judges: the hand-label file (evals/labels.py)."""
    labeller: str | None = None
    """Judges: whose labels (None: the only labeller in the file)."""
    save_judge: Path | None = None
    """Judges: save the fitted learned judge (JSON) here."""
    judge_model: str = "logistic"
    model_arg: str = "ollama"
    """Security: the live model as given (``--model``); the eval builds it itself."""
    offline_only: bool = False
    """Security: the offline (obeying model) half only."""
    through: str = "script"
    """Security: the gate the live pipeline cases stop at (``script`` / ``storyboard``)."""
    case_ids: list[str] | None = None
    """Security: only these cases."""
    providers: list[str] = field(default_factory=list)
    """Matrix: the providers, one row each."""
    run_dirs: list[Path] = field(default_factory=list)
    """Latency: directories searched for run folders."""
    vlm_run: bool = False
    """VLM judge / pairwise: call the VLM for what has no stored verdict (GPU)."""
    vlm_limit: int | None = None
    """VLM judge: only the first N items of the label set's fixed order."""


async def _interview(r: Resources) -> EvalReport:
    if r.model is None or r.ledger is None:
        raise ValueError("the interview eval needs a model and its ledger")
    return await run_interview_eval(
        r.model,
        r.ledger,
        dataset=load_briefs(r.briefs_path),
        model_label=r.model_label,
        effort=r.effort,
    )


async def _retrieval(r: Resources) -> EvalReport:
    if r.index is None or r.reranker is None:
        raise ValueError("the retrieval eval needs an index and a reranker")
    return await run_retrieval_eval(
        r.index,
        r.reranker,
        dataset=load_retrieval_queries(r.retrieval_path),
        documents=r.documents,
        embedder_name=r.embedder_name,
        index_label=r.index_label,
    )


def _script_runs(r: Resources) -> ScriptRuns:
    if r.model is None or r.ledger is None or r.index is None or r.reranker is None:
        raise ValueError("the script evals need a model, its ledger, an index and a reranker")
    if r.script_runs is None:
        r.script_runs = ScriptRuns(
            model=r.model,
            ledger=r.ledger,
            retriever=Retriever(r.index, r.reranker),
            dataset=load_briefs(r.briefs_path),
            model_label=r.model_label,
            effort=r.effort,
            retrieval_label=(
                f"{r.embedder_name} + {getattr(r.reranker, 'name', type(r.reranker).__name__)}"
                f", {r.index_label}"
            ),
            limit=r.limit,
        )
    return r.script_runs


async def _script(r: Resources) -> EvalReport:
    return await script_rubric_report(_script_runs(r))


async def _faithfulness(r: Resources) -> EvalReport:
    return await faithfulness_report(_script_runs(r))


async def _storyboard(r: Resources) -> EvalReport:
    if r.model is None or r.ledger is None:
        raise ValueError("the storyboard eval needs a model and its ledger")
    return await run_storyboard_eval(
        StoryboardRun(
            model=r.model,
            ledger=r.ledger,
            dataset=load_briefs(r.briefs_path),
            model_label=r.model_label,
            effort=r.effort,
            scripts_path=r.scripts_path,
            limit=r.limit,
        )
    )


async def _keyframes(r: Resources) -> EvalReport:
    if r.model is None or r.ledger is None or not r.keyframes:
        raise ValueError("the keyframes eval needs a model, its ledger and the media stack")
    k = r.keyframes
    return await run_keyframes_eval(
        KeyframesRun(
            model=r.model,
            ledger=r.ledger,
            images=k["images"],
            scorer=k["scorer"],
            jobs=k["jobs"],
            artifacts=k["artifacts"],
            dataset=load_briefs(r.briefs_path),
            model_label=r.model_label,
            image_label=k["image_label"],
            effort=r.effort,
            storyboards_path=r.storyboards_path,
            limit=r.limit,
            max_seconds=r.max_seconds,
            per_duration=r.per_duration,
            compare=r.compare,
            release_llm=k.get("release_llm"),
            jobs_label=k["jobs_label"],
            compare_identity=k.get("compare_identity"),
        )
    )


async def _judges(r: Resources) -> EvalReport:
    return run_judges(
        labels_path=r.labels_path,
        labeller=r.labeller,
        save_judge=r.save_judge,
        judge_model=r.judge_model,
    )


async def _research(r: Resources) -> EvalReport:
    from evals.research import run_research_eval

    if r.model is None or r.index is None or r.reranker is None:
        raise ValueError("the research eval needs a model, an index and a reranker")
    return await run_research_eval(
        r.model,
        Retriever(r.index, r.reranker),
        questions=load_retrieval_queries(r.retrieval_path),
        documents=r.documents,
        briefs=load_briefs(r.briefs_path),
        model_label=r.model_label,
        retrieval_label=(
            f"{r.embedder_name} + {getattr(r.reranker, 'name', type(r.reranker).__name__)}"
            f", {r.index_label}"
        ),
        effort=r.effort,
        limit=r.limit,
    )


async def _security(r: Resources) -> EvalReport:
    from evals.security import run_security_command

    through = "storyboard" if r.through == "storyboard" else "script"
    return await run_security_command(
        model=r.model_arg,
        offline_only=r.offline_only,
        through=through,
        case_ids=r.case_ids,
        effort=r.effort,
    )


async def _matrix(r: Resources) -> EvalReport:
    from evals.matrix import DEFAULT_PROVIDERS, run_matrix

    retriever = Retriever(r.index, r.reranker) if r.index is not None else None
    label = f"{r.embedder_name} + {getattr(r.reranker, 'name', '-')}, {r.index_label}"
    return await run_matrix(
        r.providers or list(DEFAULT_PROVIDERS),
        retriever=retriever,
        retrieval_label=label,
        progress=print,
    )


async def _vlm_judge(r: Resources) -> EvalReport:
    from evals.vlm_judge import run_vlm_judge

    return run_vlm_judge(run_model=r.vlm_run, limit=r.vlm_limit)


async def _pairwise(r: Resources) -> EvalReport:
    from evals.pairwise import run_pairwise

    return run_pairwise(run_model=r.vlm_run)


async def _latency(r: Resources) -> EvalReport:
    from evals.latency import ARCHIVE_DIR, find_runs, latency_report

    dirs = r.run_dirs or [ARCHIVE_DIR]
    return latency_report(find_runs(dirs), searched=dirs)


async def _scoring(r: Resources) -> tuple[Path, Path]:
    from evals import scoring  # media extra (torch) on use

    r.images_dir.mkdir(parents=True, exist_ok=True)
    return await scoring.run(r.images_dir)


@dataclass(frozen=True)
class EvalSpec:
    run: Callable[[Resources], Awaitable[EvalReport]] | None = None
    needs_model: bool = False
    needs_retrieval: bool = False
    needs_media: bool = False
    writes_report: Callable[[Resources], Awaitable[tuple[Path, Path]]] | None = None
    """An eval that writes its own report (returns the Markdown and JSON paths)."""


EVALS: dict[str, EvalSpec] = {
    "interview": EvalSpec(_interview, needs_model=True),
    "retrieval": EvalSpec(_retrieval, needs_retrieval=True),
    "script": EvalSpec(_script, needs_model=True, needs_retrieval=True),
    "faithfulness": EvalSpec(_faithfulness, needs_model=True, needs_retrieval=True),
    "storyboard": EvalSpec(_storyboard, needs_model=True),
    "keyframes": EvalSpec(_keyframes, needs_model=True, needs_media=True),
    "scoring": EvalSpec(writes_report=_scoring),
    "judges": EvalSpec(_judges),
    "research": EvalSpec(_research, needs_model=True, needs_retrieval=True),
    "security": EvalSpec(_security),
    "matrix": EvalSpec(_matrix, needs_retrieval=True),
    "latency": EvalSpec(_latency),
    "vlm-judge": EvalSpec(_vlm_judge),
    "pairwise": EvalSpec(_pairwise),
}


async def run_evals(
    names: Sequence[str], resources: Resources, *, out_dir: Path = REPORTS_DIR
) -> list[tuple[EvalReport, Path, Path]]:
    """Run the named evals in order; write and return each report with its two paths."""
    unknown = [n for n in names if n not in EVALS]
    if unknown:
        raise ValueError(f"unknown evals {unknown}; known: {sorted(EVALS)}")
    written = []
    for name in names:
        spec = EVALS[name]
        if spec.writes_report is not None:
            md, js = await spec.writes_report(resources)
            print(f"Report: {md}\n        {js}\n")
            continue
        assert spec.run is not None
        report = await spec.run(resources)
        md, js = write_report(report, out_dir)
        written.append((report, md, js))
    return written


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m evals.run", description="Run stage evals and write their reports."
    )
    p.add_argument("evals", nargs="+", choices=sorted(EVALS), help="evals to run, in order")
    p.add_argument(
        "--model",
        default="ollama",
        help="model for model-driven evals: 'provider' or 'provider/model' (default: ollama)",
    )
    p.add_argument(
        "--effort",
        choices=[*get_args(Effort), "default"],
        help="reasoning effort (default: 'none' for local providers, else the model default)",
    )
    p.add_argument(
        "--limit",
        type=int,
        help="script / faithfulness / storyboard / keyframes: only the first N briefs by id "
        "(research: the first N questions and briefs, a smoke run)",
    )
    p.add_argument(
        "--scripts",
        type=Path,
        default=DEFAULT_SCRIPTS,
        help="storyboard: the script eval report (.json) whose approved scripts are the input",
    )
    p.add_argument(
        "--storyboards",
        type=Path,
        default=DEFAULT_STORYBOARDS,
        help="keyframes: the storyboard eval report (.json) whose storyboards are the input",
    )
    p.add_argument(
        "--max-seconds",
        type=int,
        help="keyframes: leave out briefs whose video is longer than this (seconds)",
    )
    p.add_argument(
        "--per-duration",
        type=int,
        help="keyframes: at most N cases per brief duration, by id (a spread across lengths)",
    )
    p.add_argument(
        "--compare",
        type=Path,
        help="keyframes: an earlier keyframes report (.json) to put next to this run's numbers",
    )
    p.add_argument(
        "--images",
        type=Path,
        default=Path("runs/eval-images"),
        help="keyframes / scoring: the directory generated images are kept in",
    )
    p.add_argument("--labels", type=Path, default=LABELS_PATH, help="judges: the hand-label file")
    p.add_argument("--labeller", help="judges: whose labels (default: the only labeller)")
    p.add_argument(
        "--save-judge", type=Path, help="judges: save the fitted judge (JSON) for the gate"
    )
    p.add_argument(
        "--judge-model",
        choices=["logistic", "gbm"],
        default="logistic",
        help="judges: the model --save-judge saves (default: logistic)",
    )
    p.add_argument(
        "--offline", action="store_true", help="security: only the offline (obeying model) half"
    )
    p.add_argument(
        "--through",
        choices=["script", "storyboard"],
        default="script",
        help="security: the gate live pipeline cases stop at, unapproved (default: script)",
    )
    p.add_argument("--cases", help="security: only these case ids (comma-separated)")
    p.add_argument(
        "--providers",
        help="matrix: providers or provider/model, comma-separated "
        "(default: ollama,anthropic,gemini,openai)",
    )
    p.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        help="latency: directories holding run folders (default: evals/datasets/finished-runs)",
    )
    p.add_argument(
        "--vlm-run",
        action="store_true",
        help="vlm-judge / pairwise: call the VLM for what has no stored verdict (media extra, GPU)",
    )
    p.add_argument(
        "--vlm-limit", type=int, help="vlm-judge: only the first N items of the label set's order"
    )
    p.add_argument("--out", type=Path, default=REPORTS_DIR, help="report directory")
    return p


async def _main(args: argparse.Namespace) -> int:
    specs = [EVALS[n] for n in args.evals]
    resources = Resources(
        limit=args.limit,
        scripts_path=args.scripts,
        storyboards_path=args.storyboards,
        images_dir=args.images,
        max_seconds=args.max_seconds,
        per_duration=args.per_duration,
        compare=args.compare,
        labels_path=args.labels,
        labeller=args.labeller,
        save_judge=args.save_judge,
        judge_model=args.judge_model,
        model_arg=args.model,
        offline_only=args.offline,
        through=args.through,
        case_ids=[c for c in args.cases.split(",") if c] if args.cases else None,
        providers=[x for x in args.providers.split(",") if x] if args.providers else [],
        run_dirs=list(args.runs or []),
        vlm_run=args.vlm_run,
        vlm_limit=args.vlm_limit,
    )
    if args.effort and args.effort != "default":
        resources.effort = cast("Effort", args.effort)
    async with AsyncExitStack() as stack:
        if any(s.needs_model for s in specs):
            ref = ModelRef.parse(args.model)
            try:
                setup = build_model(ref)
            except (ConfigurationError, PricingError) as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            stack.push_async_callback(setup.close)
            spec = PROVIDERS.get(ref.provider)
            local = spec is not None and spec.local
            effort: str = args.effort or ("none" if local else "default")
            resources.model, resources.ledger = setup.model, setup.ledger
            resources.model_label = str(ref.resolve(CHEAP))
            resources.model_ref = ref.resolve(CHEAP)
            resources.effort = None if effort == "default" else cast("Effort", effort)
        if any(s.needs_media for s in specs):
            resources.keyframes = await _media_stack(stack, resources)
        if any(s.needs_retrieval for s in specs):
            # the research eval runs a local model on the GPU: retrieval stays on the CPU
            from serve.runs import RAG_DEVICE

            device = RAG_DEVICE if "research" in args.evals else None
            embedder = SentenceTransformerEmbedder(device=device)
            resources.reranker = CrossEncoderReranker(device=device)
            resources.index = await stack.enter_async_context(open_store(embedder))
            resources.embedder_name = embedder.name
            resources.index_label = "Postgres schema 'rag' (SHOWRUNNER_DATABASE_URL)"
            resources.documents = load_corpus()
        try:
            written = await run_evals(args.evals, resources, out_dir=args.out)
        except LabelsUnusable as exc:
            print(f"judges: {exc}", file=sys.stderr)
            return 1
        except NoVerdicts as exc:
            print(f"vlm-judge / pairwise: {exc}", file=sys.stderr)
            return 1
        for report, md, js in written:
            print(_summary_text(report))
            print(f"Report: {md}\n        {js}\n")
    return 0


async def _media_stack(stack: AsyncExitStack, r: Resources) -> dict[str, Any]:
    """FLUX.2 klein, the local scorers and the job table (Postgres when configured), with
    the Ollama model released before each GPU phase (``media`` extra)."""
    from serve.cli import ollama_release
    from studio.media import flux2
    from studio.scoring import KeyframeScorer
    from studio.scoring import local as scoring_models

    artifacts = FilesystemArtifactStore(r.images_dir / "artifacts")
    if os.environ.get(DATABASE_URL_ENV):
        jobs: Any = await stack.enter_async_context(open_job_store(schema="media"))
        jobs_label = "Postgres schema 'media' (SHOWRUNNER_DATABASE_URL)"
    else:
        jobs, jobs_label = MemoryJobStore(), "in memory (no cache across runs)"
    release = None
    ref = r.model_ref
    if ref is not None and ref.provider == "ollama" and ref.model:
        spec = PROVIDERS["ollama"]
        url = os.environ.get(spec.base_url_env or "") or spec.default_base_url
        release = ollama_release(url or "", ref.model)
    siglip = scoring_models.SiglipAlignment()
    return {
        "images": FluxImages(flux2.Flux2KleinProvider(artifacts=artifacts)),
        "image_label": f"{flux2.MODEL} {flux2.MODEL_VERSION}",
        "scorer": KeyframeScorer(
            artifacts,
            alignment=siglip,
            identity=siglip,  # SigLIP 2 image embeddings of the crops (one model)
            aesthetic=scoring_models.LaionAesthetic(),
            detector=scoring_models.OwlDetector(),
            style=scoring_models.CsdStyleEmbedder(),
        ),
        "jobs": jobs,
        "jobs_label": jobs_label,
        "artifacts": artifacts,
        "release_llm": release,
        # the identity features before the 2026-11-27 fix, compared on the same crops
        "compare_identity": scoring_models.DinoEmbedder(),
    }


def _summary_text(report: EvalReport) -> str:
    """The report's title, stamp and first table."""
    head, _, rest = render_markdown(report).partition("\n## ")
    first_table = rest.split("\n## ")[0]
    return f"{head}\n## {first_table}"


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(_main(_parser().parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
