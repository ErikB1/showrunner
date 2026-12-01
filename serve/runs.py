"""Running pipeline runs: what the CLI, the MCP server and the HTTP API share.

* **Opening a run** (:func:`open_run`): everything a process needs to run one held run
  (:func:`studio.graph.hold_run`): its files (``runs/`` where it started, recorded in the
  state), its ledger, the model it was started with, the retriever, the keyframes
  stage's image model, scorers and job table, the tracer, and the
  :class:`~studio.graph.Pipeline` on them. ``showrunner run`` / ``resume`` print and ask
  around it; the MCP server (:class:`RunService`) drives it in the background.
* **A further keyframes pass** (:func:`keyframes_pass`): replays a finished run's
  keyframes stage (every image a job-table cache hit with unchanged inputs).
* **Driving runs without a terminal** (:class:`RunService`): start a run, read where it
  stands, answer its question or decide at its approval gate, continue it, run a
  keyframes pass, fetch keyframe images, follow a run's events (its event log, plus a
  wake-up when this process adds to it: :meth:`RunService.changed`). Every action that
  runs the pipeline returns at once and runs in a background task of this process,
  holding the run's lease while it works and releasing it when the run pauses or ends; a
  client polls :meth:`RunService.view` (optionally waiting up to :data:`MAX_WAIT_S` for the
  run to settle) or follows the event log. A run another process holds is reported as
  ``busy``, not touched.

Configuration problems (a missing database, extra, ledger file or price) raise
:class:`RunSetupError` with a one-line message for the user.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, cast

import httpx2
import psycopg
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from kit.artifacts import ArtifactStore, FilesystemArtifactStore
from kit.llm.adapters.base import ChatModel
from kit.llm.factory import (
    CHEAP,
    PROVIDERS,
    ConfigurationError,
    ModelRef,
    UnknownModelError,
    build_model,
)
from kit.llm.ledger import JsonlSink, Ledger, LedgerError
from kit.llm.pricing import PriceTable, PricingError, default_price_table
from kit.runtime import (
    AGENT_LEDGER_LABELS,
    DATABASE_URL_ENV,
    Event,
    EventSink,
    JsonlEventSink,
    ModelDelta,
    ThreadBusyError,
    TracingSink,
    postgres_checkpointer,
    tracer_provider,
)
from kit.runtime.context import new_id
from kit.runtime.tracing import DEFAULT_TRACE_FILE
from serve import offline as offline_test_model
from serve.contact_sheet import write_contact_sheet
from serve.offline import (
    OFFLINE_MODEL,
    OFFLINE_PROVIDER,
    offline_images,
    offline_media,
    offline_model,
    offline_price_table,
    offline_scorer,
)
from serve.spend import SpendGuard
from studio.graph import (
    DEFAULT_RESEARCH_MODE,
    KeyframesSetup,
    MediaSetup,
    Pause,
    Pipeline,
    PipelineRun,
    RunLease,
    RunState,
    hold_run,
    run_config,
    run_retriever,
)
from studio.media import JobRunner, MemoryJobStore, open_job_store
from studio.media.assembly import AssemblyProvider
from studio.media.ffmpeg import KenBurnsProvider, has_ffmpeg
from studio.rag import (
    CrossEncoderReranker,
    Document,
    Embedder,
    FakeEmbedder,
    FakeReranker,
    IndexMismatchError,
    Reranker,
    Retriever,
    SentenceTransformerEmbedder,
    load_corpus,
    load_reference_file,
    open_store,
)
from studio.stages.assemble import AssembleResult, AssembleStage
from studio.stages.audio import AudioResult, AudioStage
from studio.stages.clips import ClipsResult, ClipsStage, VideoConfig
from studio.stages.common import ApprovalDecision as StageApproval
from studio.stages.common import brief_from_state
from studio.stages.interview import QUESTION_INTERRUPT_TYPE
from studio.stages.keyframes import FluxImages, KeyframesConfig, KeyframesStage, KeyframesWork
from studio.stages.research import ResearchMode
from studio.stages.research_agent import ResearchAgentError, require_tool_calling
from studio.stages.script import APPROVAL_INTERRUPT_TYPE as SCRIPT_APPROVAL
from studio.stages.script import ScriptResult
from studio.stages.storyboard import APPROVAL_INTERRUPT_TYPE as STORYBOARD_APPROVAL

__all__ = [
    "CORPUS_SCHEMA",
    "DEFAULT_RUN_DOLLARS",
    "JOB_SCHEMA_ENV",
    "MAX_WAIT_S",
    "MEDIA_HINT",
    "ML_HINT",
    "RUNS_DIR",
    "USER_SCHEMA",
    "KeyframesPass",
    "OpenRun",
    "RunActionError",
    "RunService",
    "RunSetupError",
    "Status",
    "check_research_model",
    "contact_sheet_dir",
    "event_file",
    "first_line",
    "has_media",
    "has_ml",
    "keyframes_pass",
    "ledger_file",
    "load_references",
    "ollama_release",
    "open_ledger",
    "open_run",
    "run_files",
    "trace_file",
]

Echo = Callable[[str], None]

RUNS_DIR = Path("runs")
"""Where a new run keeps its local files, resolved against the working directory when
the run starts; the absolute path is recorded in the run's state (``files``), so every
later process of the run uses the same files wherever it is started."""

CORPUS_SCHEMA = "rag"
"""The real retrieval index (bundled corpus, real embedder); only ingested into
(idempotently), never rewritten."""
USER_SCHEMA = "rag_user"
"""The users' reference material (real embedder), one set of documents per run."""

ML_HINT = (
    "the real retriever needs the optional ml extra (sentence-transformers, torch): "
    "install it with `uv sync --extra ml`, or use --provider offline"
)
MEDIA_HINT = (
    "the local image, speech and music models and the scorers need the optional media "
    "extra (torch, diffusers, transformers, kokoro-onnx): install it with "
    "`uv sync --extra media`, or use --provider offline"
)
FFMPEG_HINT = "ffmpeg and ffprobe are needed for the clips and the finished video: install ffmpeg"
DEFAULT_RUN_DOLLARS = Decimal("2.00")
"""The default dollar ceiling of a pipeline run (``--max-dollars``)."""
RAG_DEVICE = "cpu"
"""The retriever's embedder and reranker run on the CPU (see :func:`_open_retriever`): on
one 8 GB GPU they would stay loaded beside the image model."""
JOB_SCHEMA_ENV = "SHOWRUNNER_JOB_SCHEMA"
"""Overrides the job table's schema (tests use one of their own)."""
OFFLINE_KEYFRAMES = KeyframesConfig(long_side=64)
"""Offline runs: small fake images (pure-Python pixels)."""


class RunSetupError(Exception):
    """A run cannot be opened (configuration); ``str(err)`` is one line for the user."""


def check_research_model(model: ChatModel, mode: ResearchMode) -> None:
    """Research agent mode needs a model with tool calling: raise :class:`RunSetupError`
    at the start of the run instead of in the research stage."""
    if mode == "agent":
        try:
            require_tool_calling(model)
        except ResearchAgentError as exc:
            raise RunSetupError(str(exc)) from exc


def ledger_file(files: Path, run_id: str) -> Path:
    """The run's ledger (JSONL), continued by every process of the run."""
    return files / "ledger" / f"{run_id}.jsonl"


def event_file(files: Path, run_id: str) -> Path:
    """The run's event log (JSONL), continued by every process of the run."""
    return files / "events" / f"{run_id}.jsonl"


def contact_sheet_dir(files: Path, run_id: str, pass_number: int) -> Path:
    return files / "keyframes" / run_id / f"pass-{pass_number}"


def trace_file(files: Path) -> Path:
    """The local trace file (JSON-lines spans) of runs keeping their files in ``files``."""
    return files / DEFAULT_TRACE_FILE.name


def run_files(values: Mapping[str, Any], run_id: str) -> tuple[Path, Path, bool]:
    """(the run's files directory, its ledger file, whether that exists): the directory
    recorded in the state, else ``runs/`` here (a new run, or one older than the field)."""
    files = Path(str(values.get("files") or RUNS_DIR)).resolve()
    path = ledger_file(files, run_id)
    return files, path, path.exists()


def open_ledger(path: Path | None, *, table: PriceTable | None = None) -> Ledger:
    """A ledger appending to ``path`` (restored from it when it has entries)."""
    table = table if table is not None else default_price_table()
    labels = AGENT_LEDGER_LABELS  # the agent's budget reads totals by these labels
    if path is None:
        return Ledger(table=table, index_labels=labels)
    sink = JsonlSink(path)
    if path.exists() and not sink.is_empty():
        return Ledger.restore(sink, table=table, index_labels=labels)
    return Ledger(table=table, sinks=[sink], index_labels=labels)


def first_line(exc: BaseException) -> str:
    text = str(exc).strip()
    return text.splitlines()[0] if text else type(exc).__name__


def has_ml() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


def has_media() -> bool:
    return all(
        importlib.util.find_spec(m) is not None for m in ("torch", "diffusers", "kokoro_onnx")
    )


def _open_media(keyframes: KeyframesSetup, *, offline: bool, say: Echo) -> MediaSetup:
    """The media tail's models on the keyframes stage's job runner: the offline fakes
    (and the real ffmpeg providers at a tiny size), else Kokoro (CPU), ACE-Step (GPU) and
    ffmpeg; the LLM is released before the music model loads. Needs ffmpeg."""
    if not has_ffmpeg():
        raise RunSetupError(FFMPEG_HINT)
    runner = keyframes.runner
    if offline:
        return offline_media(runner, progress=say)
    from studio.media.acestep import AceStepProvider
    from studio.media.kokoro import KokoroProvider

    return MediaSetup(
        speech=KokoroProvider(),
        music=AceStepProvider(),
        ken_burns=KenBurnsProvider(runner.artifacts),
        assembler=AssemblyProvider(runner.artifacts),
        runner=runner,
        release_llm=keyframes.release_llm,
        progress=say,
    )


def ollama_release(base_url: str, model: str, say: Echo | None = None) -> Callable[[], Any]:
    """Frees Ollama's GPU memory: ``keep_alive: 0`` for the model (ordinary API use; the
    next call loads it again), then waits until ``/api/ps`` no longer lists it. A failure
    is reported with ``say`` (default: printed)."""
    say = say or (lambda line: print(line, flush=True))
    root = base_url.rstrip("/").removesuffix("/v1")

    async def release() -> None:
        try:
            async with httpx2.AsyncClient(timeout=60) as client:
                await client.post(f"{root}/api/generate", json={"model": model, "keep_alive": 0})
                for _ in range(100):
                    ps = (await client.get(f"{root}/api/ps")).json()
                    if not any(m.get("name") == model for m in ps.get("models") or []):
                        return
                    await asyncio.sleep(0.2)
        except (httpx2.HTTPError, ValueError) as exc:
            say(f"  (could not release the {model} model from Ollama: {exc})")

    return release


def load_references(paths: Sequence[Path], run_id: str) -> list[Document]:
    """The reference files as documents with run-scoped source ids (``user:<run>/<name>``,
    so two runs' files of the same name never replace each other)."""
    names = [p.name for p in paths]
    if len(set(names)) != len(names):
        raise ValueError(f"two reference files have the same name: {sorted(names)}")
    return [load_reference_file(p, source_id=f"{run_id}/{p.name}") for p in paths]


async def _open_keyframes(
    cleanup: AsyncExitStack,
    *,
    offline: bool,
    files: Path,
    run_id: str,
    ledger: Ledger,
    ref: ModelRef,
    base_url: str | None,
    say: Echo,
) -> tuple[KeyframesSetup, ArtifactStore, JsonlEventSink]:
    """The keyframes stage's image model, scorers and job runner (and the run's artifact
    store and event log): the fakes offline, else FLUX.2 klein and the local scorers
    (``media`` extra), with Ollama's model released before each GPU phase."""
    artifacts = FilesystemArtifactStore(files / "artifacts")
    schema = os.environ.get(JOB_SCHEMA_ENV) or ("media_offline" if offline else "media")
    jobs = await cleanup.enter_async_context(open_job_store(schema=schema))
    events = JsonlEventSink(event_file(files, run_id))
    cleanup.callback(events.close)
    release = None
    if offline:
        images: Any = offline_images()
        scorer = offline_scorer(artifacts)
        config = OFFLINE_KEYFRAMES
    else:
        from studio.media.flux2 import Flux2KleinProvider
        from studio.scoring import KeyframeScorer
        from studio.scoring import local as scoring_models

        images = FluxImages(Flux2KleinProvider(artifacts=artifacts))
        siglip = scoring_models.SiglipAlignment()  # alignment and identity (crop embeddings)
        scorer = KeyframeScorer(
            artifacts,
            alignment=siglip,
            identity=siglip,
            aesthetic=scoring_models.LaionAesthetic(),
            detector=scoring_models.OwlDetector(),
            style=scoring_models.CsdStyleEmbedder(),
        )
        config = None
        if ref.provider == "ollama":
            spec = PROVIDERS["ollama"]
            url = base_url or os.environ.get(spec.base_url_env or "") or spec.default_base_url
            model = ref.resolve(CHEAP).model
            if url and model:
                release = ollama_release(url, model, say)
    setup = KeyframesSetup(
        images=images,
        scorer=scorer,
        runner=JobRunner(jobs, artifacts, ledger),
        config=config,
        release_llm=release,
        progress=say,
    )
    return setup, artifacts, events


async def _open_retriever(
    cleanup: AsyncExitStack,
    offline: bool,
    documents: Sequence[Document],
    references: Sequence[str],
    echo: Echo,
) -> Retriever:
    """The run's retriever (:class:`studio.graph.RunIndex`): the bundled corpus, ingested
    idempotently, plus this run's reference files. Offline runs use the RAG fakes in
    schemas of their own (no model download, the real index untouched)."""
    embedder: Embedder
    reranker: Reranker
    if offline:
        embedder, reranker = FakeEmbedder(), FakeReranker()
        schemas = (offline_test_model.CORPUS_SCHEMA, offline_test_model.USER_SCHEMA)
    else:
        # on the CPU: a few queries per run, and the GPU stays free for the image model
        # and the scorers (CUDA models that research loads are never unloaded)
        embedder = SentenceTransformerEmbedder(device=RAG_DEVICE)
        reranker = CrossEncoderReranker(device=RAG_DEVICE)
        schemas = (CORPUS_SCHEMA, USER_SCHEMA)
    corpus = await cleanup.enter_async_context(open_store(embedder, schema=schemas[0]))
    report = await corpus.ingest(load_corpus())
    if report.added or report.replaced:
        echo(
            f"Indexed the bundled corpus into schema {schemas[0]!r}: "
            f"{len(report.added) + len(report.replaced)} documents, {report.chunks_written} "
            "chunks"
        )
    user = await cleanup.enter_async_context(open_store(embedder, schema=schemas[1]))
    if documents:
        await user.ingest(list(documents))
        echo(f"Indexed {len(documents)} reference file(s) for this run")
    return run_retriever(corpus, user, references, reranker)


# =========================================================================== open a run


@dataclass(frozen=True)
class OpenRun:
    """A held run, ready to run: :attr:`pipeline` and what the caller reports from."""

    run_id: str
    pipeline: Pipeline
    ledger: Ledger
    artifacts: ArtifactStore
    files: Path
    model_ref: str
    """``provider/model`` the run runs on (recorded in the state of a new run)."""
    references: list[str]
    """Source ids of the run's own reference documents."""


async def open_run(
    cleanup: AsyncExitStack,
    saver: Any,
    lease: RunLease,
    *,
    new: bool,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    documents: Sequence[Document] = (),
    files_dir: Path | None = None,
    echo: Echo,
    say: Echo,
    max_dollars: Decimal | None = None,
    event_sinks: Sequence[EventSink] = (),
) -> OpenRun:
    """Open everything run ``lease.run_id`` needs (see the module docstring); resources
    are closed by ``cleanup``. ``new``: a run about to start (else it must exist; it runs
    on the model it was started with unless ``provider`` / ``model`` say otherwise).
    ``files_dir``: where a new run keeps its files (default ``runs/`` here). ``echo``:
    status lines (resume, model, indexing); ``say``: progress lines of the keyframes
    stage. ``event_sinks``: also receive the run's events (after its event log).
    Raises :class:`RunSetupError`."""
    run_id = lease.run_id
    values: Mapping[str, Any] = {}
    if not new:  # resume: the run must exist; default to its model and its files
        stored = await saver.aget_tuple(run_config(run_id))
        values = stored.checkpoint["channel_values"] if stored is not None else {}
        if not values:
            raise RunSetupError(f"no run {run_id!r} in the checkpoint database")
        echo(f"Resuming run {run_id}: {values.get('request') or ''}")
    recorded = str(values.get("model") or "")
    if provider is not None:
        ref = ModelRef(provider, model)
    elif recorded:
        ref = ModelRef.parse(recorded)
    else:
        raise RunSetupError("the run has no recorded model; pass --provider")
    offline = ref.provider == OFFLINE_PROVIDER
    if offline and ref.model not in (None, OFFLINE_MODEL):
        raise RunSetupError(f"the offline test model is {OFFLINE_MODEL!r}, not {ref.model!r}")
    if not offline and not has_ml():
        raise RunSetupError(ML_HINT)
    if not offline and not has_media():
        raise RunSetupError(MEDIA_HINT)

    # The run's files: recorded at the start (absolute), so any working directory works.
    where = values if not new or files_dir is None else {"files": str(files_dir)}
    files, ledger_path, ledger_exists = run_files(where, run_id)
    if not new and not ledger_exists:
        raise RunSetupError(
            f"the run's ledger file {ledger_path} is missing, so the cost of its "
            "earlier calls is unknown; restore the file (the run keeps its files in "
            f"{files}) and resume again"
        )
    try:
        table = offline_price_table() if offline else default_price_table()
        ledger = open_ledger(ledger_path, table=table)
    except (OSError, LedgerError, PricingError) as exc:
        raise RunSetupError(f"cannot open the ledger: {exc}") from exc
    cleanup.callback(ledger.close)
    try:
        if offline:
            setup = build_model(offline_model(), ledger=ledger)
            model_ref = f"{OFFLINE_PROVIDER}/{OFFLINE_MODEL}"
        else:
            setup = build_model(
                ref,
                ledger=ledger,
                base_urls={ref.provider: base_url} if base_url else None,
            )
            model_ref = str(ref.resolve(CHEAP))
    except UnknownModelError as exc:
        known = ", ".join(exc.catalogued) or "none"
        raise RunSetupError(
            f"{exc.provider} model {exc.model!r} has no capability profile (catalogued: {known})"
        ) from exc
    except (ConfigurationError, PricingError) as exc:
        raise RunSetupError(str(exc)) from exc
    cleanup.push_async_callback(setup.close)
    tracer = tracer_provider(path=trace_file(files))
    cleanup.callback(tracer.shutdown)
    note = "  (OFFLINE TEST MODEL: deterministic, not a real model)" if offline else ""
    echo(f"Model: {model_ref}{note}")

    references = (
        [d.source_id for d in documents] if new else values.get("reference_source_ids") or []
    )
    try:
        retriever = await _open_retriever(cleanup, offline, documents, references, echo)
    except (OSError, psycopg.Error, IndexMismatchError) as exc:
        raise RunSetupError(f"cannot open the retrieval index: {first_line(exc)}") from exc
    try:
        keyframes, artifacts, events = await _open_keyframes(
            cleanup,
            offline=offline,
            files=files,
            run_id=run_id,
            ledger=ledger,
            ref=ref,
            base_url=base_url,
            say=say,
        )
    except (OSError, psycopg.Error) as exc:
        raise RunSetupError(f"cannot open the media job table: {first_line(exc)}") from exc
    media = _open_media(keyframes, offline=offline, say=say)
    spec = PROVIDERS.get(ref.provider)
    pipeline = Pipeline(
        setup.model,
        ledger=ledger,
        tracer=tracer,
        checkpointer=saver,
        retriever=retriever,
        # a thinking local model spends its small output budget on reasoning otherwise
        effort="none" if spec is not None and spec.local else None,
        keyframes=keyframes,
        media=media,
        event_sinks=[events, *event_sinks],
        max_dollars=max_dollars,  # the run's dollar ceiling for this process (None: its own)
    )
    return OpenRun(
        run_id=run_id,
        pipeline=pipeline,
        ledger=ledger,
        artifacts=artifacts,
        files=files,
        model_ref=model_ref,
        references=list(references),
    )


# =========================================================================== keyframes pass


@dataclass(frozen=True)
class MediaPass:
    """The media tail replayed after a further keyframes pass."""

    audio: AudioResult
    clips: ClipsResult
    video: AssembleResult


@dataclass(frozen=True)
class KeyframesPass:
    """A finished further keyframes pass (see :func:`keyframes_pass`)."""

    work: KeyframesWork
    ledger: Ledger
    artifacts: ArtifactStore
    files: Path
    media: MediaPass | None = None
    """The media tail of the same pass (None: the run has no finished video to replay)."""


async def keyframes_pass(
    cleanup: AsyncExitStack,
    saver: Any,
    run_id: str,
    *,
    echo: Echo,
    say: Echo,
    event_sinks: Sequence[EventSink] = (),
) -> KeyframesPass:
    """Run the keyframes stage again on finished run ``run_id``'s approved storyboard,
    replaying its first pass (its revised prompts and scores reused), then, when the run
    has a finished video, the media tail on the new keyframes (narration, music, clips,
    assembly: with unchanged inputs every job is a cache hit and the pass costs $0; the
    video goes to ``videos/<run>/pass-<n>/``). The caller holds the run
    (:func:`studio.graph.hold_run`). Raises :class:`RunSetupError`; a failure of a stage
    itself propagates."""
    stored = await saver.aget_tuple(run_config(run_id))
    values: Mapping[str, Any] = stored.checkpoint["channel_values"] if stored else {}
    if not values:
        raise RunSetupError(f"no run {run_id!r} in the checkpoint database")
    if not values.get("keyframes_result"):
        raise RunSetupError(
            f"run {run_id} has no keyframes yet: finish it with `showrunner resume`"
        )
    prior = KeyframesWork.model_validate(values["keyframes_result"])
    ref = ModelRef.parse(str(values.get("model") or ""))
    offline = ref.provider == OFFLINE_PROVIDER
    if not offline and not has_media():
        raise RunSetupError(MEDIA_HINT)
    files, ledger_path, ledger_exists = run_files(values, run_id)
    if not ledger_exists:
        raise RunSetupError(f"the run's ledger file {ledger_path} is missing")
    try:
        table = offline_price_table() if offline else default_price_table()
        ledger = open_ledger(ledger_path, table=table)
        cleanup.callback(ledger.close)
        model_setup = build_model(offline_model() if offline else ref, ledger=ledger)
    except (OSError, LedgerError, PricingError, ConfigurationError) as exc:
        raise RunSetupError(str(exc)) from exc
    cleanup.push_async_callback(model_setup.close)
    try:
        setup, artifacts, events = await _open_keyframes(
            cleanup,
            offline=offline,
            files=files,
            run_id=run_id,
            ledger=ledger,
            ref=ref,
            base_url=None,
            say=say,
        )
    except (OSError, psycopg.Error) as exc:
        raise RunSetupError(f"cannot open the media job table: {first_line(exc)}") from exc
    tracer = tracer_provider(path=trace_file(files))
    cleanup.callback(tracer.shutdown)
    spec = PROVIDERS.get(ref.provider)
    stage = KeyframesStage(
        model_setup.model,
        images=setup.images,
        scorer=setup.scorer,
        runner=setup.runner,
        effort="none" if spec is not None and spec.local else None,
        sinks=(TracingSink(tracer, ledger=ledger), events, *event_sinks),
        event_sinks=[events, *event_sinks],
        release_llm=setup.release_llm,
        progress=say,
    )
    done = {int(k[0]) for k in ledger.group_by("label:keyframes_pass", run_id=run_id) if k[0]}
    pass_number = max(done | {prior.pass_number}) + 1
    max_dollars = str(values.get("max_dollars") or "")
    work = stage.new_work(
        prior.storyboard,
        run_id=run_id,
        aspect_ratio="16:9",  # unused with prior: the prior's frame size is kept
        max_dollars=Decimal(max_dollars) if max_dollars else None,
        prior=prior,
        pass_number=pass_number,
    )
    echo(
        f"Keyframes pass {pass_number} of run {run_id}: replaying pass "
        f"{prior.pass_number} ({len(prior.shots)} shots)"
    )
    work = await stage.run(work, prior=prior)
    media = None
    if values.get("assemble_result"):
        tail = _open_media(setup, offline=offline, say=say)
        media = await _media_pass(
            values, work, tail, files=files, max_dollars=max_dollars or None,
            event_sinks=[events, *event_sinks],
        )  # fmt: skip
    return KeyframesPass(work=work, ledger=ledger, artifacts=artifacts, files=files, media=media)


async def _media_pass(
    values: Mapping[str, Any],
    work: KeyframesWork,
    media: MediaSetup,
    *,
    files: Path,
    max_dollars: str | None,
    event_sinks: Sequence[EventSink],
) -> MediaPass:
    """The audio, clips and assemble stages on ``work`` (a further keyframes pass), with
    the pipeline pass's video size and crossfade, labelled with the same pass number."""
    run_id, n = work.run_id, work.pass_number
    script = ScriptResult.model_validate(values["script_result"]).script
    brief = brief_from_state(values)
    first = ClipsResult.model_validate(values["clips_result"])
    common: dict[str, Any] = {
        "runner": media.runner,
        "event_sinks": event_sinks,
        "progress": media.progress,
    }
    audio = await AudioStage(
        speech=media.speech, music=media.music, release_llm=media.release_llm, **common
    ).run(script, work.storyboard, brief, run_id=run_id, pass_number=n, max_dollars=max_dollars)
    clips = await ClipsStage(
        ken_burns=media.ken_burns,
        paid=media.paid_video,
        config=VideoConfig(crossfade_s=first.crossfade_s),
        **common,
    ).run(
        work,
        audio.timing,
        aspect_ratio=brief.aspect_ratio,
        run_id=run_id,
        pass_number=n,
        max_dollars=max_dollars,
        size=(first.width, first.height),
    )
    video = await AssembleStage(assembler=media.assembler, **common).run(
        work, audio, clips, files=files, run_id=run_id, pass_number=n, max_dollars=max_dollars
    )
    return MediaPass(audio=audio, clips=clips, video=video)


# =========================================================================== the service

MAX_WAIT_S = 30.0
"""The longest :meth:`RunService.view` waits for a running run to settle: well under the
usual MCP / HTTP client timeouts (a minute or more)."""

PROGRESS_LINES = 200
"""Progress lines kept per run (in this process)."""

Status = Literal[
    "running",
    "waiting_for_answer",
    "waiting_for_review",
    "waiting",
    "finished",
    "stopped",
    "failed",
    "busy",
    "not_found",
]
"""Where a run stands for :class:`RunService` clients:

* ``running``: this process is working on it (poll again);
* ``waiting_for_answer``: the interview asks a question (``answer``);
* ``waiting_for_review``: an approval gate (``review``: approve or revise);
* ``waiting``: a pause of a type this service has no action for;
* ``finished``: the pipeline reached its end (``result``);
* ``stopped``: a step did not finish (a killed process): ``continue`` runs it again;
* ``failed``: the last action here failed (``error``); the run keeps its last checkpoint;
* ``busy``: another process holds the run (e.g. a terminal ``showrunner resume``);
* ``not_found``: no such run.
"""

ProgressFactory = Callable[[Echo], Callable[[str, Mapping[str, Any]], None]]
"""Makes a run's progress callback (node name, update) from a line writer."""

_STAGE_ERRORS: tuple[type[BaseException], ...] = (Exception,)
"""Every failure of a background action ends the action (the run keeps its last
checkpoint) and is reported with the run's view, never raised into the server."""


_PAUSE_STATUS: dict[str, Status] = {
    QUESTION_INTERRUPT_TYPE: "waiting_for_answer",
    SCRIPT_APPROVAL: "waiting_for_review",
    STORYBOARD_APPROVAL: "waiting_for_review",
}


class RunActionError(Exception):
    """An action does not fit the run's state (answering a run that asks nothing,
    revising with no revisions left, ...); ``str(err)`` says why, for the client."""


@dataclass
class _Activity:
    """What this process did with one run: its background task and progress lines."""

    lines: deque[str] = field(default_factory=lambda: deque(maxlen=PROGRESS_LINES))
    task: asyncio.Task[None] | None = None
    action: str = ""
    error: str | None = None
    busy: str | None = None
    ledger: Ledger | None = None
    """The running action's ledger (the cost view reads it instead of the file)."""
    keyframes_pass: dict[str, Any] | None = None
    """Summary of the last further keyframes pass run here."""

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    def say(self, line: str) -> None:
        if line.strip():
            self.lines.append(line)


class RunService:
    """Runs pipeline runs in background tasks of this process (see the module
    docstring). Open with :meth:`open` (the Postgres checkpointer); every method returns
    promptly; :meth:`view` reports where a run stands."""

    def __init__(
        self,
        saver: Any,
        *,
        provider: str,
        model: str | None = None,
        base_url: str | None = None,
        max_dollars: Decimal | None = DEFAULT_RUN_DOLLARS,
        files_dir: Path | None = None,
        progress: ProgressFactory | None = None,
        log: Echo | None = None,
        guard: SpendGuard | None = None,
    ) -> None:
        """``provider`` / ``model`` / ``base_url``: what new runs run on (a run continues
        on the model it was started with). ``max_dollars``: new runs' default dollar
        ceiling. ``files_dir``: where new runs keep their files (default ``runs/`` in the
        working directory). ``progress``: formats node updates into progress lines.
        ``log``: also receives every progress line (e.g. stderr). ``guard``: a global
        spend cap (:mod:`serve.spend`): every action that runs the pipeline gets its
        dollar ceiling from it, or is refused with :class:`~serve.spend.SpendCapError`;
        a further keyframes pass (which takes no ceiling) is then refused."""
        self.saver = saver
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self.max_dollars = max_dollars
        self.files_dir = (files_dir or RUNS_DIR).resolve()
        self.progress = progress
        self.log = log
        self.guard = guard
        self._activity: dict[str, _Activity] = {}
        self._viewer = _viewer(saver)
        self._pulses: dict[str, asyncio.Event] = {}
        self._leases: dict[str, asyncio.Lock] = {}

    @classmethod
    @asynccontextmanager
    async def open(cls, **settings: Any) -> AsyncIterator[RunService]:
        """A service on the Postgres checkpointer (``SHOWRUNNER_DATABASE_URL``); its
        background actions are cancelled when the block ends (runs keep their last
        checkpoint)."""
        async with AsyncExitStack() as stack:
            try:
                saver = await stack.enter_async_context(postgres_checkpointer())
            except (ValueError, OSError, psycopg.Error) as exc:
                raise RunSetupError(
                    f"cannot open the checkpoint database: {first_line(exc)} (start it with "
                    f"`docker compose up -d db` and set {DATABASE_URL_ENV})"
                ) from exc
            service = cls(saver, **settings)
            try:
                yield service
            finally:
                await service.close()

    async def close(self) -> None:
        tasks = [a.task for a in self._activity.values() if a.task is not None]
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError):
                await asyncio.wait({task})

    # ------------------------------------------------------------------ actions

    async def start(
        self,
        request: str,
        *,
        max_dollars: Decimal | None = None,
        research_mode: ResearchMode = DEFAULT_RESEARCH_MODE,
    ) -> dict[str, Any]:
        """Start a new run on ``request`` (``research_mode``: ``"fixed"`` or ``"agent"``);
        returns its view (``running``)."""
        if not request.strip():
            raise RunActionError("the request is empty")
        offline = self.provider == OFFLINE_PROVIDER
        if not offline and not has_ml():
            raise RunSetupError(ML_HINT)
        if not offline and not has_media():
            raise RunSetupError(MEDIA_HINT)
        ceiling = max_dollars if max_dollars is not None else self.max_dollars
        run_id = new_id("run-")

        async def start(run: PipelineRun, opened: OpenRun) -> None:
            check_research_model(opened.pipeline.model, research_mode)
            await run.start(
                request,
                model=opened.model_ref,
                files=str(opened.files),
                reference_source_ids=opened.references,
                max_dollars=str(ceiling) if ceiling is not None else "",
                research_mode=research_mode,
            )

        await self._launch(run_id, "start", start, new=True, own_ceiling=ceiling)
        return await self.view(run_id)

    async def answer(self, run_id: str, pause_id: str, answer: str) -> dict[str, Any]:
        """Answer the interview question the run waits at; ``pause_id`` is that pause's
        id from the view (an answer to an earlier question is refused, never applied to
        the next one)."""
        if not answer.strip():
            raise RunActionError("the answer is empty")
        pause = await self._pause(
            run_id, pause_id, (QUESTION_INTERRUPT_TYPE,), "an interview answer"
        )
        return await self._resume(run_id, "answer", pause.interrupt_id, answer.strip())

    async def review(
        self,
        run_id: str,
        pause_id: str,
        decision: Literal["approve", "revise"],
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Approve, or send back with ``notes``, the script or storyboard the run waits at;
        ``pause_id`` is that gate's pause id from the view (so a repeated or late decision
        can never approve a gate the client has not seen)."""
        if decision == "revise" and not (notes or "").strip():
            raise RunActionError("a revise decision needs notes: say what should change")
        pause = await self._pause(
            run_id,
            pause_id,
            (SCRIPT_APPROVAL, STORYBOARD_APPROVAL),
            "a review (approve or revise)",
        )
        if decision == "revise" and "revise" not in (pause.value.get("decisions") or []):
            raise RunActionError("no revisions left at this gate: approve it")
        try:
            value = StageApproval(decision=decision, notes=notes).model_dump(exclude_none=True)
        except ValueError as exc:
            raise RunActionError(first_line(exc)) from exc
        return await self._resume(run_id, f"review ({decision})", pause.interrupt_id, value)

    async def proceed(self, run_id: str, *, max_dollars: Decimal | None = None) -> dict[str, Any]:
        """Continue a run whose last step did not finish (``stopped`` / ``failed``);
        ``max_dollars``: a new dollar ceiling for this action (e.g. after a budget stop;
        None: the run's own)."""
        self._check_idle(run_id)
        state = await self._viewer.state(run_id)
        if not state.exists:
            raise RunActionError(f"no run {run_id!r}")
        if state.finished:
            raise RunActionError(f"run {run_id} is finished")
        if state.pause is not None:
            raise RunActionError(f"run {run_id} waits at {state.pause.type}: answer that")

        async def proceed(run: PipelineRun, opened: OpenRun) -> None:
            await run.proceed()

        await self._launch(run_id, "continue", proceed, new=False, max_dollars=max_dollars)
        return await self.view(run_id)

    async def keyframes_pass(self, run_id: str) -> dict[str, Any]:
        """A further keyframes pass over a finished run (see :func:`keyframes_pass`)."""
        self._check_idle(run_id)
        state = await self._viewer.state(run_id)
        if not state.finished or state.keyframes is None:
            raise RunActionError(f"run {run_id} has no keyframes yet (status: finish it first)")
        await self._launch(run_id, "keyframes pass", None, new=False)
        return await self.view(run_id)

    # ------------------------------------------------------------------ reading

    async def view(self, run_id: str, *, wait_s: float = 0) -> dict[str, Any]:
        """Where the run stands (JSON): ``status`` (:data:`Status`), the pending pause,
        progress lines, error, result and cost. With ``wait_s`` (at most
        :data:`MAX_WAIT_S`), first waits that long for a running action to settle."""
        act = self._activity.get(run_id)
        if act is not None and act.running and wait_s > 0:
            assert act.task is not None
            await asyncio.wait({act.task}, timeout=min(wait_s, MAX_WAIT_S))
        state = await self._viewer.state(run_id)
        held = state.exists and not self.running(run_id) and await self._held(run_id)
        act = self._activity.get(run_id) or _Activity()  # an action may have started
        status: Status
        if act.running:
            status = "running"
        elif held:
            status = "busy"
        elif not state.exists:
            status = "failed" if act.error else "not_found"
        elif state.finished:
            status = "finished"
        elif state.pause is not None:
            status = _PAUSE_STATUS.get(state.pause.type, "waiting")
        else:
            status = "failed" if act.error else "stopped"
        view: dict[str, Any] = {
            "run_id": run_id,
            "status": status,
            "request": state.request,
            "model": state.model,
            "last_action": act.action or None,
            "error": act.error,
            "busy": (act.busy or "another process holds the run") if status == "busy" else None,
            "progress": list(act.lines)[-20:],
            "pause": (
                {
                    "type": state.pause.type,
                    "pause_id": state.pause.interrupt_id,
                    **state.pause.value,
                }
                if state.pause is not None and status != "running"
                else None
            ),
            "result": _result(state) if status == "finished" else None,
            "keyframes_pass": act.keyframes_pass,
            "cost": self._cost(run_id, state, act),
        }
        return view

    async def files(self, run_id: str) -> Path | None:
        """The run's files directory (ledger, event log, artifacts): the one its state
        records, or this service's for a run started here that has no state yet; None
        for an unknown run."""
        state = await self._viewer.state(run_id)
        if state.exists:
            return run_files(state.values, run_id)[0]
        return self.files_dir if run_id in self._activity else None

    def running(self, run_id: str) -> bool:
        """Whether an action of this process is working on the run."""
        act = self._activity.get(run_id)
        return act is not None and act.running

    def changed(self, run_id: str) -> asyncio.Event:
        """Set when this process next adds an event to the run's event log, or its
        action on the run ends. Take it *before* reading the log, then wait on it: nothing
        written after the read is missed. (Events written by another process wake
        nobody: a follower polls for those.)"""
        return self._pulses.setdefault(run_id, asyncio.Event())

    def _wake(self, run_id: str) -> None:
        pulse = self._pulses.pop(run_id, None)
        if pulse is not None:
            pulse.set()

    async def keyframes(self, run_id: str) -> dict[str, Any]:
        """The run's keyframes (its pipeline pass): per shot the gate result, the accepted
        image's digest and its scores."""
        work = await self._work(run_id)
        return {
            "run_id": run_id,
            "pass": work.pass_number,
            "shots": [_shot(s) for s in work.shots],
            "generated": work.generated,
            "cache_hits": work.cache_hits,
            "budget_trip": work.budget_trip,
        }

    async def keyframe_image(self, run_id: str, shot_id: str) -> tuple[bytes, str, dict[str, Any]]:
        """The accepted keyframe of ``shot_id``: (image bytes, media type, the shot's
        summary)."""
        work = await self._work(run_id)
        shot = work.shot(shot_id)
        if shot is None:
            known = ", ".join(s.id for s in work.shots)
            raise RunActionError(f"run {run_id} has no shot {shot_id!r} (shots: {known})")
        if shot.accepted is None:
            raise RunActionError(f"shot {shot_id} has no keyframe ({shot.status})")
        state = await self._viewer.state(run_id)
        files, _, _ = run_files(state.values, run_id)
        store = FilesystemArtifactStore(files / "artifacts")
        try:
            data = await store.get(shot.accepted)
            manifest = await store.manifest(shot.accepted)
        except (OSError, KeyError, ValueError) as exc:
            raise RunActionError(
                f"the image of shot {shot_id} is not in {files / 'artifacts'}: {first_line(exc)}"
            ) from exc
        return data, manifest.media_type, _shot(shot)

    async def contact_sheet(self, run_id: str) -> Path:
        """The directory of the contact sheet of the run's keyframes (its pipeline pass):
        ``index.html`` and ``img/<digest>.png``, written on the first call."""
        work = await self._work(run_id)
        files = await self.files(run_id)
        assert files is not None  # the run exists
        out = contact_sheet_dir(files, run_id, work.pass_number)
        if not (out / "index.html").exists():
            store = FilesystemArtifactStore(files / "artifacts")
            try:
                await write_contact_sheet(work, store, out, title=f"Keyframes: {run_id}")
            except (OSError, KeyError, ValueError) as exc:
                raise RunActionError(f"cannot write the contact sheet: {first_line(exc)}") from exc
        return out

    # ------------------------------------------------------------------ internals

    def _check_idle(self, run_id: str) -> None:
        act = self._activity.get(run_id)
        if act is not None and act.running:
            raise RunActionError(
                f"run {run_id} is running ({act.action}); poll get_run until it settles"
            )

    async def _pause(
        self, run_id: str, pause_id: str, types: tuple[str, ...], wanted: str
    ) -> Pause:
        """The pause ``pause_id`` the run waits at, of one of ``types``; else refused."""
        self._check_idle(run_id)
        state = await self._viewer.state(run_id)
        if not state.exists:
            raise RunActionError(f"no run {run_id!r}")
        pause = state.pause
        if pause is None or pause.type not in types:
            where = _describe(pause) if pause is not None else "no pause"
            raise RunActionError(f"run {run_id} does not wait for {wanted} (it is at: {where})")
        if pause.interrupt_id != pause_id:
            raise RunActionError(
                f"the run moved on: that pause is no longer pending; it now waits at "
                f"{_describe(pause)} (pause_id {pause.interrupt_id}); read it with get_run"
            )
        return pause

    async def _resume(
        self, run_id: str, action: str, interrupt_id: str, value: Any
    ) -> dict[str, Any]:
        async def resume(run: PipelineRun, opened: OpenRun) -> None:
            state = await run.state()
            if state.pause is None or state.pause.interrupt_id != interrupt_id:
                raise RunActionError("the run moved on before the answer arrived")
            await run.answer(state.pause, value)

        await self._launch(run_id, action, resume, new=False)
        return await self.view(run_id)

    async def _held(self, run_id: str) -> bool:
        """Whether another process holds the run (tries its lease and lets go). Probes
        and the actions' lease taking are serialised per run, so concurrent views never
        see each other's probe (or refuse an action) as another process."""
        async with self._lease_lock(run_id):
            try:
                async with hold_run(self.saver, run_id):
                    return False
            except ThreadBusyError:
                return True

    def _lease_lock(self, run_id: str) -> asyncio.Lock:
        return self._leases.setdefault(run_id, asyncio.Lock())

    async def _launch(
        self,
        run_id: str,
        action: str,
        work: Callable[[PipelineRun, OpenRun], Awaitable[None]] | None,
        *,
        new: bool,
        max_dollars: Decimal | None = None,
        own_ceiling: Decimal | None = None,
    ) -> None:
        """Run ``work`` (None: a keyframes pass) in a background task holding the run;
        returns once the lease is taken (or refused: the view says ``busy``). Raises
        :class:`RunSetupError` at once without ffmpeg (every run opens the media tail).
        With a :attr:`guard`, the action's dollar ceiling is the guard's grant (raises
        :class:`~serve.spend.SpendCapError`); ``own_ceiling``: a new run's own ceiling."""
        current = self._activity.get(run_id)
        if current is not None and current.running:
            raise RunActionError(f"run {run_id} is running ({current.action})")
        guard = self.guard
        if guard is not None:  # the cap first: a refusal never depends on the setup
            if work is None:
                raise RunActionError(
                    "a further keyframes pass is not available on a server with a spend cap"
                )
            if not new:
                own_ceiling = max_dollars
                if own_ceiling is None:
                    recorded = (await self._viewer.state(run_id)).max_dollars
                    own_ceiling = Decimal(recorded) if recorded else None
            max_dollars = await guard.reserve(run_id, own_ceiling)  # raises SpendCapError
        if not has_ffmpeg():
            if guard is not None:
                guard.release(run_id)
            raise RunSetupError(FFMPEG_HINT)
        act = self._activity.setdefault(run_id, _Activity())
        act.action, act.error, act.busy = action, None, None
        held: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        act.task = asyncio.create_task(self._background(run_id, act, work, new, held, max_dollars))
        if guard is not None:
            act.task.add_done_callback(lambda _: guard.release(run_id))
        act.task.add_done_callback(lambda _: self._wake(run_id))
        await asyncio.wait({held, act.task}, return_when=asyncio.FIRST_COMPLETED)

    async def _background(
        self,
        run_id: str,
        act: _Activity,
        work: Callable[[PipelineRun, OpenRun], Awaitable[None]] | None,
        new: bool,
        held: asyncio.Future[None],
        max_dollars: Decimal | None,
    ) -> None:
        publish = _Publisher(self, run_id, asyncio.get_running_loop())

        def say(line: str) -> None:
            act.say(line)
            if self.log is not None:
                self.log(f"[{run_id}] {line}")

        try:
            async with AsyncExitStack() as cleanup:
                try:
                    async with self._lease_lock(run_id):
                        lease = await cleanup.enter_async_context(hold_run(self.saver, run_id))
                except ThreadBusyError as exc:
                    act.busy = str(exc)
                    return
                held.set_result(None)
                say(f"{act.action}: started")
                if work is None:
                    done = await keyframes_pass(
                        cleanup, self.saver, run_id, echo=say, say=say, event_sinks=[publish]
                    )
                    act.keyframes_pass = await _pass_summary(done)
                else:
                    opened = await open_run(
                        cleanup,
                        self.saver,
                        lease,
                        new=new,
                        provider=self.provider if new else None,
                        model=self.model if new else None,
                        base_url=self.base_url,
                        files_dir=self.files_dir,
                        echo=say,
                        say=say,
                        max_dollars=max_dollars,
                        event_sinks=[publish],
                    )
                    act.ledger = opened.ledger
                    update = self.progress(say) if self.progress is not None else None
                    await work(opened.pipeline.run(lease, on_update=update), opened)
                say(f"{act.action}: done")
        except asyncio.CancelledError:
            act.error = f"{act.action} was interrupted (the server stopped)"
            raise
        except RunActionError as exc:
            act.error = str(exc)
        except RunSetupError as exc:
            act.error = f"setup: {exc}"
        except _STAGE_ERRORS as exc:
            act.error = f"{act.action} failed: {type(exc).__name__}: {first_line(exc)}"
        finally:
            act.ledger = None
            if act.error:
                say(f"error: {act.error}")
            if not held.done():
                held.set_result(None)

    async def _work(self, run_id: str) -> KeyframesWork:
        state = await self._viewer.state(run_id)
        if not state.exists:
            raise RunActionError(f"no run {run_id!r}")
        if state.keyframes is None:
            raise RunActionError(f"run {run_id} has no keyframes yet")
        return state.keyframes

    def _cost(self, run_id: str, state: RunState, act: _Activity) -> dict[str, Any] | None:
        ledger = act.ledger
        if ledger is None:
            if not state.exists:
                return None
            _, path, exists = run_files(state.values, run_id)
            if not exists:
                return None
            offline = state.model.startswith(f"{OFFLINE_PROVIDER}/")
            try:
                table = offline_price_table() if offline else default_price_table()
                ledger = Ledger(table=table, entries=JsonlSink(path).load())
            except (OSError, LedgerError, PricingError):
                return None
        totals = ledger.totals(run_id=run_id)
        return {
            "dollars": format(totals.cost_total.normalize(), "f") if totals.cost_total else "0",
            "calls": totals.calls,
            "complete": totals.cost_complete,
        }


class _Publisher:
    """An event sink that wakes the run's followers (:meth:`RunService.changed`); it
    sits after the event log, so the event is in the file when they read. Safe from any
    thread; it never blocks the run."""

    def __init__(self, service: RunService, run_id: str, loop: asyncio.AbstractEventLoop):
        self.service, self.run_id, self.loop = service, run_id, loop

    def write(self, event: Event) -> None:
        if not isinstance(event, ModelDelta):  # deltas are not in the log
            self.loop.call_soon_threadsafe(self.service._wake, self.run_id)


def _viewer(saver: Any) -> Pipeline:
    """A pipeline used only to read runs' states from ``saver`` (the graph's shape is
    what reading needs); it never runs a node, so its model and media are placeholders."""
    ledger = Ledger(table=offline_price_table(), index_labels=AGENT_LEDGER_LABELS)
    store = FilesystemArtifactStore(Path(os.devnull))
    return Pipeline(
        offline_model(),
        ledger=ledger,
        tracer=tracer_provider(exporter=InMemorySpanExporter()),
        checkpointer=saver,
        retriever=Retriever(cast(Any, None), None),
        keyframes=KeyframesSetup(
            images=offline_images(),
            scorer=offline_scorer(store),
            runner=JobRunner(MemoryJobStore(), store, ledger),
        ),
        media=offline_media(JobRunner(MemoryJobStore(), store, ledger)),
    )


def _describe(pause: Pause) -> str:
    """A pause in a few words, for messages."""
    value = pause.value
    if pause.type == QUESTION_INTERRUPT_TYPE:
        return f"question {value.get('number')} ({value.get('field')})"
    if "version" in value:
        return f"{pause.type} version {value.get('version')}"
    return pause.type


def _result(state: RunState) -> dict[str, Any]:
    interview = state.interview
    out: dict[str, Any] = {
        "brief": interview.brief.model_dump(mode="json")
        if interview is not None and interview.brief is not None
        else None,
        "interview_complete": interview is not None and interview.brief is not None,
    }
    if state.script is not None:
        script = state.script.script
        out["script"] = {"title": script.title, "scenes": len(script.scenes)}
    if state.storyboard is not None:
        out["shots"] = len(state.storyboard.storyboard.shots)
    work = state.keyframes
    if work is not None:
        out["keyframes"] = {
            "passed": sum(s.status == "passed" for s in work.shots),
            "failed": sum(s.status == "failed" for s in work.shots),
            "no_keyframe": sum(s.status == "no_keyframe" for s in work.shots),
            "budget_trip": work.budget_trip,
        }
    out["video"] = _video(state.assembly)
    return out


def _video(done: AssembleResult | None) -> dict[str, Any] | None:
    """The finished short (``result.video`` of a run's view), None until it is assembled."""
    if done is None:
        return None
    return {
        "path": done.path,
        "manifest": done.manifest,
        "digest": done.digest,
        "duration_s": round(done.duration_s, 3),
        "width": done.width,
        "height": done.height,
        "pass": done.pass_number,
    }


def _shot(shot: Any) -> dict[str, Any]:
    cand = shot.candidate(shot.accepted) if shot.accepted else None
    scores = cand.scores if cand is not None else None
    attempt = next((a for a in shot.attempts if a.number == shot.accepted_attempt), None)
    return {
        "id": shot.id,
        "status": shot.status,
        "attempt": shot.accepted_attempt,
        "attempts": len(shot.attempts),
        "digest": shot.accepted,
        "prompt": attempt.prompt if attempt is not None else None,
        "alignment": scores.get("alignment") if scores else None,
        "aesthetic": scores.get("aesthetic") if scores else None,
        "failures": cand.failures if cand is not None else [],
    }


async def _pass_summary(done: KeyframesPass) -> dict[str, Any]:
    work = done.work
    totals = done.ledger.group_by("label:keyframes_pass", run_id=work.run_id).get(
        (str(work.pass_number),)
    )
    sheet = await write_contact_sheet(
        work,
        done.artifacts,
        contact_sheet_dir(done.files, work.run_id, work.pass_number),
        title=f"Keyframes: {work.run_id}",
    )
    return {
        "pass": work.pass_number,
        "passed": sum(s.status == "passed" for s in work.shots),
        "shots": len(work.shots),
        "generated": work.generated,
        "cache_hits": work.cache_hits,
        "dollars": (
            format(totals.cost_total.normalize(), "f")
            if totals is not None and totals.cost_total
            else "0"
        ),
        "contact_sheet": str(sheet),
        "budget_trip": work.budget_trip,
        "video": _video(done.media.video) if done.media is not None else None,
        "media_dollars": _media_dollars(done),
    }


def _media_dollars(done: KeyframesPass) -> str | None:
    """What the pass's media tail charged (from the ledger; None: no media tail ran)."""
    if done.media is None:
        return None
    totals = done.ledger.group_by("label:media_pass", run_id=done.work.run_id).get(
        (str(done.work.pass_number),)
    )
    return format(totals.cost_total.normalize(), "f") if totals and totals.cost_total else "0"
