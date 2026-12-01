"""``showrunner`` command line (Typer).

Agent demo commands:

* ``showrunner agent-demo --provider {anthropic,gemini,openai,ollama}``: runs the demo
  tool-using agent (``examples/agent_demo.py``, the same definition for every provider)
  and prints the answer, the tool calls, the typed stop reason, the demo's own check and
  a cost/latency summary from the ledger. ``--replay`` answers from the bundled cassette
  (kept in the repository checkout, ``tests/integration/fixtures/agent_demo/``) instead of
  the network and says plainly whether that cassette was recorded live or written by hand
  from the provider's documentation. ``--record`` runs live and saves the run as the
  bundled cassette (only if it shows the intended behaviour).
* ``showrunner providers``: each provider's default models, API key presence, prices and
  client-side rate-limit guess.

Pipeline commands (the studio pipeline, :mod:`studio.graph`, on the Postgres checkpointer
at ``SHOWRUNNER_DATABASE_URL``):

* ``showrunner run "<request>" --provider P [--model M] [--base-url U] [--reference F]...
  [--research fixed|agent]``:
  starts a run and prints its run id; asks each interview question and reads the answer
  (from the terminal, or one line per answer from stdin when it is not a TTY); prints the
  brief, the retrieved passages and the plot; shows the script for approval (``approve``
  or ``revise: <notes>``); draws the storyboard (character bible, shots per scene) and
  shows it for approval the same way; then makes the keyframes (character references,
  candidates per shot, scores, gate, prompt revisions: :mod:`studio.stages.keyframes`),
  the narration and music (:mod:`studio.stages.audio`), one clip per shot
  (:mod:`studio.stages.clips`) and the finished short (:mod:`studio.stages.assemble`)
  with progress lines, and prints the approved script and storyboard, the keyframes
  summary, the contact sheet's path, the run's cost and, last, the finished video's path,
  its duration and the run's cost. ``--max-dollars`` is the run's dollar ceiling (checked
  before every image, media job and prompt revision). The research stage runs as a
  tool-using agent by default (:mod:`studio.stages.research_agent`; it needs a model with
  tool calling, else exit 2 at the start) and prints one line on what the agent did;
  ``--research fixed`` restores the fixed searches. The mode is recorded in the run, so
  ``resume`` uses it.
  ``--provider offline`` is the deterministic offline test model (``serve/offline.py``)
  with the fake image provider and fake scorers, not a real model; real providers need
  the ``ml`` extra (the real retriever) and the ``media`` extra (FLUX.2 klein, the
  local scorers, Kokoro, ACE-Step). Every provider needs ffmpeg (clips and assembly; the
  offline run makes a real, tiny mp4).
* ``showrunner resume <run_id>``: continues the run in this process, on the model it
  was started with (``--provider`` / ``--model`` override): a pending question or
  approval is shown again, a step that stopped (killed process, model error) is
  continued, a finished run's result is printed.
* ``showrunner keyframes <run_id>``: a further pass over a finished run's approved
  storyboard: the keyframes, replaying the first pass (its revised prompts and scores
  reused), then the media tail (narration, music, clips, assembly) on them: with
  unchanged inputs every image, clip, line and the video are job-table cache hits, so the
  pass calls no model, scorer or LLM and costs $0; prints the pass's summary, its own
  contact sheet and its video (``videos/<run_id>/pass-<n>/``).
* ``showrunner trace <run_id>``: the run's trace as a text tree, from its trace file.

A new run keeps its files under ``runs/`` in the working directory and records that
directory's absolute path in its state (``files``), so later processes use the same
ledger ``runs/ledger/<run_id>.jsonl``, event log ``runs/events/<run_id>.jsonl``, trace
file ``runs/traces.jsonl``, images ``runs/artifacts/`` (content-addressed) and contact
sheets ``runs/keyframes/<run_id>/pass-<n>/index.html`` and finished videos with their
manifests ``runs/videos/<run_id>/pass-<n>/{<run_id>.mp4,manifest.json}`` wherever they
start. Media jobs
are in the Postgres job table (schema ``media``; offline runs ``media_offline``;
``SHOWRUNNER_JOB_SCHEMA`` overrides, for tests). Pauses are shown by the handler
registered for their type in :data:`PAUSE_HANDLERS`. Run setup (files, ledger, model,
retriever, keyframes stage, pipeline) is shared with the MCP server: :mod:`serve.runs`. Retrieval:
the bundled corpus in schema ``rag`` and reference files in ``rag_user`` (real embedder
and reranker), or the RAG fakes in the offline schemas.

Exit codes of ``run`` / ``resume`` / ``keyframes``: 0 keyframes made; 2 configuration
error; 3 a budget ceiling stopped the run (``BudgetStopped``: the run is saved; resume
it with a higher ceiling, ``resume <run_id> --max-dollars N``) or the dollar ceiling
stopped the keyframes (the run is finished with what it has); 4 a stage failed or the
run waits at a pause type this CLI cannot handle (the run is
saved); 6 interview incomplete (question cap reached); 7 the run is held by another
process; 8 input ended at a pause (the run is saved); 130 interrupted (the run is saved).

Exit codes of ``agent-demo`` (``EXIT_*``): 0 the run completed and passed the demo's
check; 2 configuration error (missing key, unknown model, no price, bad option, missing
cassette); 3 the run stopped on its budget (dollars, tokens, time or turns); 4 the run
stopped for another reason (model error, refusal, max_tokens, loop) or a model call
failed; 5 a replayed run did not match its cassette (a request differed, or a completed
run left recorded calls unplayed); 6 the run completed but failed the demo's check (wrong
number or a required tool call missing); 130 interrupted (Ctrl-C; the cost of the calls
already made is printed first).
"""

from __future__ import annotations

import asyncio
import os
import re
import signal
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import httpx2
import psycopg
import typer

from examples.agent_demo import (
    DEFAULT_MAX_DOLLARS,
    EXPECTED_ANSWER,
    TASK,
    build_agent,
    check_result,
    tool_calls_of,
)
from kit.agents import AgentResult, StopReason
from kit.artifacts import ArtifactStore
from kit.llm.errors import LLMError
from kit.llm.factory import (
    CHEAP,
    PROVIDERS,
    WRITING,
    ConfigurationError,
    ModelRef,
    ModelSetup,
    UnknownModelError,
    build_model,
)
from kit.llm.ledger import Ledger, LedgerError
from kit.llm.pricing import PricingError, default_price_table
from kit.llm.retry import RetryPolicy
from kit.runtime import (
    DATABASE_URL_ENV,
    ModelDelta,
    RunContext,
    ThreadBusyError,
    ToolCallFinished,
    postgres_checkpointer,
    read_spans_jsonl,
    render_trace,
)
from kit.runtime.context import new_id
from kit.testing.cassettes import CassetteError, CassetteMismatch, CassetteTransport
from serve.contact_sheet import write_contact_sheet
from serve.offline import (
    OFFLINE_PROVIDER,
)
from serve.runs import (
    DEFAULT_RUN_DOLLARS,
    JOB_SCHEMA_ENV,
    MEDIA_HINT,
    ML_HINT,
    RUNS_DIR,
    RunSetupError,
    check_research_model,
    contact_sheet_dir,
    keyframes_pass,
    ledger_file,
    ollama_release,
    open_run,
    trace_file,
)
from serve.runs import first_line as _first_line
from serve.runs import has_media as _has_media
from serve.runs import has_ml as _has_ml
from serve.runs import load_references as _load_references
from serve.runs import open_ledger as _open_ledger
from serve.spend import DEFAULT_CAPS, SpendCaps
from studio.budgets import BudgetStopped, RunBudgets
from studio.graph import (
    ASSEMBLE,
    AUDIO,
    CLIPS,
    DEFAULT_RESEARCH_MODE,
    INTERVIEW,
    PLOT,
    RESEARCH,
    Pause,
    RunLease,
    RunState,
    hold_run,
    run_config,
)
from studio.media import UnsupportedMediaRequest
from studio.rag import (
    Document,
)
from studio.schemas import CharacterBible, Scene, Script, SourcePassage, Storyboard
from studio.stages.assemble import AssembleResult
from studio.stages.audio import AudioResult
from studio.stages.clips import ClipsResult
from studio.stages.common import ApprovalDecision, StageInputError
from studio.stages.interview import (
    QUESTION_INTERRUPT_TYPE,
    InterviewError,
    InterviewQuestion,
    InterviewResult,
)
from studio.stages.keyframes import (
    START_NODE as KEYFRAMES_START_NODE,
)
from studio.stages.keyframes import (
    KeyframesWork,
)
from studio.stages.plot import PlotError, PlotResult
from studio.stages.research import AgentResearch, ResearchMode, ResearchResult
from studio.stages.script import (
    APPROVAL_INTERRUPT_TYPE,
    REVIEW_NODE,
    ScriptApproval,
    ScriptError,
)
from studio.stages.storyboard import (
    APPROVAL_INTERRUPT_TYPE as STORYBOARD_APPROVAL_TYPE,
)
from studio.stages.storyboard import (
    BIBLE_NODE,
    MERGE_NODE,
    SHOTS_NODE,
    ContinuityRound,
    StoryboardApproval,
    StoryboardError,
)
from studio.stages.storyboard import (
    REVIEW_NODE as STORYBOARD_REVIEW_NODE,
)

__all__ = [
    "CASSETTE_DIR",
    "EXIT_BUDGET",
    "EXIT_BUSY",
    "EXIT_CHECK_FAILED",
    "EXIT_CONFIG",
    "EXIT_INTERRUPTED",
    "EXIT_MISMATCH",
    "EXIT_NO_ANSWER",
    "EXIT_OK",
    "EXIT_STOPPED",
    "JOB_SCHEMA_ENV",
    "PAUSE_HANDLERS",
    "DemoOptions",
    "DemoOutcome",
    "RunOptions",
    "app",
    "cassette_path",
    "format_keyframes",
    "format_script",
    "format_storyboard",
    "handle_pause",
    "ledger_file",
    "ollama_release",
    "run_agent_demo",
    "run_keyframes_pass",
    "run_pipeline",
]

EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_BUDGET = 3
EXIT_STOPPED = 4
EXIT_MISMATCH = 5
EXIT_CHECK_FAILED = 6
EXIT_BUSY = 7
EXIT_NO_ANSWER = 8
EXIT_INTERRUPTED = 130

_BUDGET_STOPS = frozenset(
    {
        StopReason.BUDGET_DOLLARS,
        StopReason.BUDGET_TOKENS,
        StopReason.BUDGET_TIME,
        StopReason.MAX_TURNS,
    }
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CASSETTE_DIR = REPO_ROOT / "tests" / "integration" / "fixtures" / "agent_demo"
"""Bundled cassettes of the demo run, ``<provider>.yaml``. They live in the repository
checkout (next to the tests that replay them), not in an installed wheel."""

REPLAY_API_KEY = "replay-no-key"
"""Placeholder key for replays: the cassette transport never sends anything anywhere."""


class DemoProvider(StrEnum):
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    OPENAI = "openai"
    OLLAMA = "ollama"


def cassette_path(provider: str) -> Path:
    return CASSETTE_DIR / f"{provider}.yaml"


app = typer.Typer(
    name="showrunner",
    help="Showrunner: multi-agent content studio on a provider-agnostic agent kit.",
    no_args_is_help=True,
    add_completion=False,
)


# =========================================================================== agent-demo


@dataclass
class DemoOptions:
    provider: str
    model: str | None = None
    task: str = TASK
    stream: bool = False
    max_dollars: Decimal | None = DEFAULT_MAX_DOLLARS
    max_output_tokens: int | None = None
    ledger_path: Path | None = None
    replay: bool = False
    record: bool = False
    cassette: Path | None = None
    base_url: str | None = None
    http_client: httpx2.AsyncClient | None = None
    """Injected HTTP client (tests); overrides --replay/--record transports."""


@dataclass
class DemoOutcome:
    exit_code: int
    result: AgentResult | None = None
    ledger: Ledger | None = None
    lines: list[str] = field(default_factory=list)


Echo = Callable[[str], None]


def _replay_banner(path: Path, transport: CassetteTransport, provider: str) -> list[str]:
    rule = "=" * 78
    shown = path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path
    if transport.source == "recorded":
        when = transport.cassette.recorded_at or "unknown date"
        kind = (
            f"RECORDED LIVE from {provider} on {when}. The responses are real but old; "
            "nothing is sent to the provider now."
        )
    else:
        kind = (
            "AUTHORED BY HAND from the provider's API documentation (source: "
            f"authored-from-docs). It has never been run against {provider}: this is NOT "
            "a live run and proves nothing about the live API."
        )
    return [
        rule,
        f"REPLAY: every model response below is replayed from the cassette {shown}.",
        f"The cassette was {kind}",
        "The agent loop, tools, reliability stack, adapter and ledger run for real.",
        rule,
    ]


def _cassette_problem(opts: DemoOptions, default_model: str | None) -> str | None:
    """Options a cassette (recorded with the default task, model and output budget, not
    streamed) cannot answer."""
    if opts.stream:
        return "the cassettes hold non-streamed calls; drop --stream"
    if opts.task != TASK:
        return "a cassette holds the default task only; drop --task"
    custom = (opts.model or default_model) != default_model or opts.max_output_tokens is not None
    if custom and opts.cassette is None:
        return (
            f"the bundled {opts.provider} cassette was made with {default_model} and its "
            "default output budget; drop --model / --max-output-tokens or pass --cassette"
        )
    if opts.cassette is None and not CASSETTE_DIR.is_dir():
        return (
            "the bundled cassettes live in the repository checkout "
            "(tests/integration/fixtures/agent_demo/), which this installation does not "
            "have; run from a checkout or pass --cassette PATH"
        )
    return None


def _base_url(opts: DemoOptions) -> str | None:
    spec = PROVIDERS[opts.provider]
    env = os.environ.get(spec.base_url_env) if spec.base_url_env else None
    return opts.base_url or env or spec.default_base_url


async def run_agent_demo(opts: DemoOptions, echo: Echo) -> DemoOutcome:
    """Everything ``agent-demo`` does; returns the exit code (and the run for tests).
    Raises ``asyncio.CancelledError`` (after printing the cost so far) when interrupted."""
    if opts.replay and opts.record:
        echo("error: --replay and --record are mutually exclusive")
        return DemoOutcome(EXIT_CONFIG)
    spec = PROVIDERS.get(opts.provider)
    if spec is None:
        echo(f"error: unknown provider {opts.provider!r}")
        return DemoOutcome(EXIT_CONFIG)
    default_model = spec.defaults.get(CHEAP)
    model_id = opts.model or default_model or ""
    cassette_mode = "replay" if opts.replay else "record" if opts.record else None
    if cassette_mode is not None and (problem := _cassette_problem(opts, default_model)):
        echo(f"error: --{cassette_mode}: {problem}")
        return DemoOutcome(EXIT_CONFIG)

    async with AsyncExitStack() as cleanup:
        try:
            ledger = _open_ledger(opts.ledger_path)
        except (OSError, LedgerError, PricingError) as exc:
            echo(f"error: cannot open the ledger: {exc}")
            return DemoOutcome(EXIT_CONFIG)
        cleanup.callback(ledger.close)  # releases a JSONL file lock; totals stay readable

        transport: CassetteTransport | None = None
        http_client = opts.http_client
        path = opts.cassette or cassette_path(opts.provider)
        if cassette_mode is not None and http_client is None:
            try:
                transport = CassetteTransport(
                    path, mode=cassette_mode, provider=opts.provider, scenario="agent_demo"
                )
            except CassetteError as exc:
                echo(f"error: {exc}")
                return DemoOutcome(EXIT_CONFIG)
            http_client = httpx2.AsyncClient(transport=transport)
            cleanup.push_async_callback(http_client.aclose)
        if opts.replay and transport is not None:
            for line in _replay_banner(path, transport, opts.provider):
                echo(line)

        try:
            setup = build_model(
                ModelRef(opts.provider, model_id),
                ledger=ledger,
                http_client=http_client,
                # A replay must not depend on the shell: no keys, no base-URL overrides.
                api_keys={opts.provider: REPLAY_API_KEY} if opts.replay else None,
                base_urls={opts.provider: opts.base_url} if opts.base_url else None,
                # A cassette must hold exactly one attempt per call.
                retry=RetryPolicy(max_attempts=1) if cassette_mode else None,
                env={} if opts.replay else None,
            )
        except UnknownModelError as exc:
            known = ", ".join(exc.catalogued) or "none"
            echo(
                f"error: {exc.provider} model {exc.model!r} has no capability profile, so "
                f"the CLI cannot run it (catalogued: {known})"
            )
            return DemoOutcome(EXIT_CONFIG)
        except (ConfigurationError, PricingError) as exc:
            echo(f"error: {exc}")
            return DemoOutcome(EXIT_CONFIG)
        cleanup.push_async_callback(setup.close)

        try:
            outcome = await _run(opts, setup, echo, model_id)
        except CassetteMismatch as exc:  # raised through the SDK and the loop
            first = transport.failures[0] if transport and transport.failures else exc
            echo(f"error: the run did not match the cassette: {first}")
            return DemoOutcome(EXIT_MISMATCH, None, ledger)

        if transport is not None and opts.replay:
            if transport.failures:
                echo(f"error: the run did not match the cassette: {transport.failures[0]}")
                outcome.exit_code = EXIT_MISMATCH
            elif outcome.result is not None and outcome.result.completed and transport.remaining:
                total = len(transport.cassette.interactions)
                echo(
                    f"error: the run completed but {transport.remaining} of {total} recorded "
                    f"call(s) in {path} were never requested: the replay does not match"
                )
                outcome.exit_code = EXIT_MISMATCH
        if transport is not None and opts.record:
            check = check_result(outcome.result) if outcome.result is not None else None
            if check is not None and check.ok:
                transport.cassette.notes = (
                    "Recorded live with `showrunner agent-demo --provider "
                    f"{opts.provider} --record` (default task, model {model_id})."
                )
                transport.finish()
                echo(f"Recorded the run to {path} (source: recorded).")
            else:
                echo(
                    f"Not recorded: the run did not show the intended behaviour; {path} unchanged."
                )
        return outcome


_REPEATED_SUFFIX = re.compile(r"((?: at [\w.:/-]+))(?:\1)+")


def _clean(message: str) -> str:
    """One copy of each repeated `` at provider/model`` suffix the layers append."""
    return _REPEATED_SUFFIX.sub(r"\1", message)


async def _run(opts: DemoOptions, setup: ModelSetup, echo: Echo, model_id: str) -> DemoOutcome:
    tier = "cheap tier" if model_id == PROVIDERS[opts.provider].defaults.get(CHEAP) else "custom"
    budget = f"${opts.max_dollars}" if opts.max_dollars is not None else "none"
    out = "model default" if opts.max_output_tokens is None else str(opts.max_output_tokens)
    echo(
        f"Provider: {opts.provider}   model: {model_id} ({tier})   dollar budget: {budget}   "
        f"max output tokens: {out}"
    )
    echo(f"Task: {opts.task}")
    agent = build_agent(
        setup.model,
        ledger=setup.ledger,
        max_dollars=opts.max_dollars,
        max_output_tokens=opts.max_output_tokens,
        streaming=opts.stream,
    )
    compiled = agent.compile()
    run_id = new_id("demo-")
    started = time.perf_counter()
    try:
        async with compiled.stream(
            opts.task, context=RunContext(run_id=run_id), include_deltas=opts.stream
        ) as events:
            if opts.stream:
                echo("")
            line_open = False
            thinking: set[int] = set()
            async for event in events:
                if not opts.stream:
                    continue
                if isinstance(event, ModelDelta) and event.kind == "reasoning":
                    if event.turn not in thinking:  # one progress marker per model call
                        thinking.add(event.turn)
                        print(f"  [turn {event.turn}: thinking...]", flush=True)
                elif isinstance(event, ModelDelta) and event.kind == "text":
                    print(event.text, end="", flush=True)
                    line_open = True
                elif isinstance(event, ToolCallFinished):
                    if line_open:
                        print()
                        line_open = False
                    print(f"  [tool {event.tool}: {event.outcome}]", flush=True)
            if line_open:
                print()
        result = events.result
        assert result is not None
    except LLMError as exc:  # a misconfiguration the loop does not turn into a stop
        wall = time.perf_counter() - started
        echo(f"error: model call failed ({type(exc).__name__}): {_clean(str(exc))}")
        _print_costs(echo, setup.ledger, run_id, None, wall)
        return DemoOutcome(EXIT_STOPPED, None, setup.ledger)
    except asyncio.CancelledError:  # Ctrl-C: show what was already spent, then stop
        wall = time.perf_counter() - started
        echo("")
        echo("Interrupted: the cost of the calls completed so far:")
        _print_costs(echo, setup.ledger, run_id, None, wall)
        raise
    wall = time.perf_counter() - started

    echo("")
    echo(f"Answer: {result.text.strip() or '(no text)'}")
    calls = tool_calls_of(result)
    echo(f"Tool calls ({len(calls)}):")
    for call in calls:
        echo(f"  turn {call.turn}  {call}")
    stop = result.stop
    reason = result.stop_reason
    detail = f": {_clean(stop.detail)}" if stop is not None and stop.detail else ""
    echo(f"Stop reason: {reason.value if reason else 'paused'}{detail}")
    if stop is not None and stop.budget_trip is not None:
        echo(f"Budget trip: {stop.budget_trip}")
    if reason is StopReason.MAX_TOKENS:
        echo(
            f"Hint: the model used its whole output budget ({out}); a thinking model can "
            "spend it all on reasoning. Raise it with --max-output-tokens N."
        )
    error_type = stop.error.type if stop is not None and stop.error is not None else ""
    spec = PROVIDERS[opts.provider]
    if spec.local and "Connection" in f"{error_type} {detail}":
        echo(f"Hint: is the {opts.provider} server running at {_base_url(opts)}?")

    checked = opts.task == TASK
    check = check_result(result)
    if not checked:
        echo("Check: skipped (custom task)")
    elif check.ok:
        echo(
            "Check: ok (both items looked up, kg -> lb converted, answer contains "
            f"{EXPECTED_ANSWER})"
        )
    else:
        echo(f"Check: FAILED ({'; '.join(check.problems())})")
    _print_costs(echo, setup.ledger, run_id, result, wall)

    if reason is StopReason.COMPLETED:
        code = EXIT_OK if check.ok or not checked else EXIT_CHECK_FAILED
    elif reason in _BUDGET_STOPS:
        code = EXIT_BUDGET
    else:
        code = EXIT_STOPPED
    return DemoOutcome(code, result, setup.ledger)


def _print_costs(
    echo: Echo, ledger: Ledger, run_id: str, result: AgentResult | None, wall: float
) -> None:
    """This run's calls only (a --ledger file may hold earlier runs)."""
    echo("")
    echo("Cost / latency (from the ledger)")
    echo(ledger.render_summary(run_id))
    entries = [e for e in ledger.entries if e.run_id == run_id]
    used = sorted({f"{e.provider}/{e.model} (reported: {e.provider_model})" for e in entries})
    totals = ledger.totals(run_id=run_id)
    echo(f"Model used: {', '.join(used) or '(no billed call)'}")
    turns = result.turns if result is not None else 0
    echo(
        f"Turns: {turns}   model calls: {totals.calls}   wall time: {wall:.2f} s   "
        f"model latency: {totals.latency_ms / 1000:.2f} s"
    )
    free = entries and all(e.cost is not None and e.cost.free for e in entries)
    note = " (provider declared free in the price table)" if free else ""
    complete = "" if totals.cost_complete else " (INCOMPLETE: some calls have no price)"
    exact = format(totals.cost_total.normalize(), "f") if totals.cost_total else "0"
    echo(f"Dollars (exact): ${exact}{note}{complete}")


@app.command("agent-demo")
def agent_demo(
    provider: Annotated[
        DemoProvider, typer.Option("--provider", "-p", help="Which provider runs the agent.")
    ],
    model: Annotated[
        str | None, typer.Option(help="Model id (default: the provider's cheap tier).")
    ] = None,
    task: Annotated[
        str, typer.Option(help="The user task (the demo's check runs on the default only).")
    ] = TASK,
    stream: Annotated[bool, typer.Option("--stream", help="Stream text as it arrives.")] = False,
    max_dollars: Annotated[
        str,
        typer.Option(help="Hard per-run dollar ceiling, checked before every call."),
    ] = str(DEFAULT_MAX_DOLLARS),
    max_output_tokens: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Output token budget per model call, the same for every provider "
            "(default: the model's own default).",
        ),
    ] = None,
    ledger: Annotated[
        Path | None,
        typer.Option("--ledger", help="Append the run's ledger entries to this JSONL file."),
    ] = None,
    replay: Annotated[
        bool,
        typer.Option(
            "--replay",
            help="Answer from the bundled cassette (in the repository checkout) instead of "
            "the network.",
        ),
    ] = False,
    record: Annotated[
        bool,
        typer.Option(
            "--record",
            help="Run live and save the run as the bundled cassette (if it behaves).",
        ),
    ] = False,
    cassette: Annotated[
        Path | None, typer.Option(help="Cassette for --replay / --record (default: bundled).")
    ] = None,
    base_url: Annotated[
        str | None, typer.Option(help="Override the provider's base URL (local hosts).")
    ] = None,
) -> None:
    """Run the demo tool-using agent on one provider and print a cost/latency summary.

    Exit codes: 0 completed and correct, 2 configuration error, 3 budget stop, 4 other
    stop or model error, 5 replay mismatch, 6 completed but the demo's check failed,
    130 interrupted."""
    try:
        dollars = Decimal(max_dollars)
    except InvalidOperation:
        typer.echo(f"error: --max-dollars must be a number, got {max_dollars!r}")
        raise typer.Exit(EXIT_CONFIG) from None
    if not dollars.is_finite() or dollars < 0:
        typer.echo("error: --max-dollars must be a non-negative number")
        raise typer.Exit(EXIT_CONFIG)
    opts = DemoOptions(
        provider=provider.value,
        model=model,
        task=task,
        stream=stream,
        max_dollars=dollars,
        max_output_tokens=max_output_tokens,
        ledger_path=ledger,
        replay=replay,
        record=record,
        cassette=cassette,
        base_url=base_url,
    )
    try:
        outcome = asyncio.run(run_agent_demo(opts, typer.echo))
    except KeyboardInterrupt:
        typer.echo("Interrupted.")
        raise typer.Exit(EXIT_INTERRUPTED) from None
    raise typer.Exit(outcome.exit_code)


# =========================================================================== pipeline runs


class ResearchOption(StrEnum):
    FIXED = "fixed"
    """The fixed searches built from the brief."""
    AGENT = "agent"
    """A tool-using agent chooses its own searches and passages."""


_DEFAULT_RESEARCH = ResearchOption(DEFAULT_RESEARCH_MODE)


class RunProvider(StrEnum):
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    OPENAI = "openai"
    OLLAMA = "ollama"
    OFFLINE = "offline"
    """The deterministic offline test model (``serve/offline.py``), not a real model."""


Ask = Callable[[], str | None]
"""Reads one answer line (``None``: end of input)."""


def read_answer() -> str | None:
    """One line from the terminal (``> `` prompt) or, when stdin is not a TTY, from
    stdin; ``None`` at end of input.

    The read blocks the event loop, where asyncio's own SIGINT handler would only take
    effect after it returns; so Python's default handler is installed for the read, and
    one Ctrl-C raises ``KeyboardInterrupt`` right here."""
    previous = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        if sys.stdin.isatty():
            try:
                return input("> ")
            except EOFError:
                return None
        line = sys.stdin.readline()
        if not line:
            return None
        _say(f"> {line.rstrip()}")  # keep a piped run's output readable
        return line.rstrip("\n")
    finally:
        if previous is not None:
            signal.signal(signal.SIGINT, previous)


_TERMINAL_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
"""Control characters other than tab and newline (ESC, CSI, BEL, backspace, carriage
return, ...): the pipeline prints text it did not write (reference file titles, passages
quoted in the script, model output), and an escape sequence in it could rewrite what the
terminal shows at an approval."""


def terminal_safe(text: str) -> str:
    """``text`` with terminal control characters shown as ``?`` (tab and newline kept)."""
    return _TERMINAL_CONTROL.sub("?", text)


def _say(text: str) -> None:
    """Echo (control characters neutralised, :func:`terminal_safe`) and flush (a piped
    run's output is read line by line)."""
    typer.echo(terminal_safe(text))
    sys.stdout.flush()


# --------------------------------------------------------------------------- pauses


class UnsupportedPauseError(Exception):
    """The run waits at a pause this CLI has no handler for."""


PauseHandler = Callable[[Pause, Echo, Ask], Any]
"""Shows a pause and returns the resume value (``None``: no answer, end of input)."""


def _ask_interview_question(pause: Pause, echo: Echo, ask: Ask) -> str | None:
    question = InterviewQuestion.model_validate(pause.value)
    echo("")
    echo(
        f"Question {question.number}/{question.max_questions} ({question.field}): "
        f"{question.question}"
    )
    if question.reason:
        echo(f"  (asked again: {question.reason})")
    while True:
        line = ask()
        if line is None:
            return None
        if line.strip():
            return line.strip()
        echo("  (an answer is needed)")


def format_script(script: Script) -> list[str]:
    """A script as text lines (the approval display and the final result)."""
    lines = [f"Title: {script.title}"]
    for number, scene in enumerate(script.scenes, start=1):
        cites = ", ".join(f"[{n}]" for n in scene.citations) or "none"
        lines.append(f"  Scene {number} ({scene.duration_s} s; cites {cites})")
        lines.append(f"    Visuals:   {scene.visuals}")
        lines.append(f"    Narration: {scene.narration or '(none)'}")
    return lines


def format_research_agent(agent: AgentResearch) -> str:
    """One line on what the research agent did (counts and the stop reason only: its
    queries and reasons are model text and stay in the run's state)."""
    searches = len(agent.searches)
    added = agent.topped_up + (1 if agent.reference_added_by_code else 0)
    return (
        f"Research agent: {searches} search{'es' if searches != 1 else ''}, "
        f"{len(agent.kept)} passage(s) kept, {added} added by code "
        f"(stopped: {agent.stop_reason})"
    )


def format_sources(sources: Sequence[SourcePassage]) -> list[str]:
    lines: list[str] = []
    for p in sources:
        origin = "your reference" if p.user_supplied else (p.author or "library")
        lines.append(f"  [{p.number}] {p.title} ({origin}; {p.location})")
    return lines or ["  (none)"]


_APPROVE = frozenset({"approve", "a", "yes", "y", "ok"})
_REVISE = re.compile(r"^(?:revise|r)\b[\s:]*(.*)$", re.IGNORECASE)


def _ask_script_approval(pause: Pause, echo: Echo, ask: Ask) -> dict[str, Any] | None:
    approval = ScriptApproval.model_validate(pause.value)
    echo("")
    echo(
        f"Script for approval: version {approval.version} (writer/critic: "
        f"{approval.refine_outcome}; revisions left: {approval.revisions_left})"
    )
    for line in format_script(approval.script):
        echo(line)
    echo(f"Total: {approval.total_duration_s} s (target {approval.target_duration_s} s)")
    echo("Sources:")
    for line in format_sources(approval.sources):
        echo(line)
    if approval.open_problems:
        echo("Open problems (the writer/critic loop did not resolve them):")
        for problem in approval.open_problems:
            echo(f"  - {problem}")
    return _read_decision(echo, ask, can_revise="revise" in approval.decisions)


def _read_decision(echo: Echo, ask: Ask, *, can_revise: bool) -> dict[str, Any] | None:
    """Read ``approve`` / ``revise: <notes>`` at an approval gate (``None``: end of input)."""
    echo(
        'Type "approve", or "revise: <what to change>".'
        if can_revise
        else 'No revisions left: type "approve".'
    )
    while True:
        line = ask()
        if line is None:
            return None
        text = line.strip()
        if text.lower() in _APPROVE:
            return ApprovalDecision(decision="approve").model_dump(exclude_none=True)
        revise = _REVISE.match(text)
        if revise is None:
            echo('  (type "approve", or "revise: <what to change>")')
            continue
        if not can_revise:
            echo('  (no revisions left: type "approve")')
            continue
        notes = revise.group(1).strip()
        while not notes:
            echo("  What should change?")
            more = ask()
            if more is None:
                return None
            notes = more.strip()
        return ApprovalDecision(decision="revise", notes=notes).model_dump()


def format_bible(bible: CharacterBible) -> list[str]:
    lines = [f"Style: {bible.style}", "Characters:"]
    lines += [f"  {c.name} ({c.role}): {c.look}" for c in bible.characters] or ["  (none)"]
    return lines


def format_storyboard(storyboard: Storyboard, scenes: Sequence[Scene]) -> list[str]:
    """A storyboard as text lines: the bible, then each scene's shots under it."""
    lines = format_bible(storyboard.bible)
    for number, scene in enumerate(scenes, start=1):
        lines.append(f"  Scene {number} ({scene.duration_s} s): {scene.visuals}")
        for shot in storyboard.shot_list.of_scene(number):
            cast = ", ".join(shot.characters) or "nobody"
            lines.append(f"    {shot.id} ({shot.duration_s} s) {shot.framing}; on screen: {cast}")
            lines.append(f"      Setting:      {shot.setting}")
            lines.append(f"      Action:       {shot.action}")
            lines.append(f"      Image prompt: {shot.image_prompt}")
            lines.append(f"      Narration:    {shot.narration or '(none)'}")
    return lines


def _ask_storyboard_approval(pause: Pause, echo: Echo, ask: Ask) -> dict[str, Any] | None:
    approval = StoryboardApproval.model_validate(pause.value)
    check = "passed" if approval.continuity_passed else "NOT passed"
    echo("")
    echo(
        f"Storyboard for approval: version {approval.version} (continuity check {check} after "
        f"{approval.rounds} round(s); revisions left: {approval.revisions_left})"
    )
    for line in format_storyboard(approval.storyboard, approval.scenes):
        echo(line)
    shots = len(approval.storyboard.shots)
    echo(
        f"Total: {shots} shots, {approval.total_duration_s} s (script "
        f"{approval.script_duration_s} s)"
    )
    if approval.open_problems:
        echo("Open problems (the continuity loop did not resolve them):")
        for problem in approval.open_problems:
            echo(f"  - {problem}")
    return _read_decision(echo, ask, can_revise="revise" in approval.decisions)


PAUSE_HANDLERS: dict[str, PauseHandler] = {
    QUESTION_INTERRUPT_TYPE: _ask_interview_question,
    APPROVAL_INTERRUPT_TYPE: _ask_script_approval,
    STORYBOARD_APPROVAL_TYPE: _ask_storyboard_approval,
}
"""Pause type → handler. A new pause type adds one entry."""


def handle_pause(pause: Pause, echo: Echo, ask: Ask) -> Any:
    handler = PAUSE_HANDLERS.get(pause.type)
    if handler is None:
        raise UnsupportedPauseError(
            f"the run waits at a pause of type {pause.type!r}, which this CLI cannot "
            f"handle (supported: {', '.join(sorted(PAUSE_HANDLERS))})"
        )
    return handler(pause, echo, ask)


# --------------------------------------------------------------------------- progress


class _Shown:
    """Prints each stage's outcome once per process, as its node finishes."""

    def __init__(self, echo: Echo) -> None:
        self.echo = echo
        self.brief = False

    def update(self, node: str, values: Mapping[str, Any]) -> None:
        echo = self.echo
        if node == INTERVIEW and values.get("interview_result"):
            result = InterviewResult.model_validate(values["interview_result"])
            if result.brief is not None:
                self.show_brief(result)
        elif node == RESEARCH and values.get("research_result"):
            research = ResearchResult.model_validate(values["research_result"])
            echo("")
            if research.agent is not None:
                echo(format_research_agent(research.agent))
            echo(f"Research: {len(research.passages)} passages retrieved")
            for line in format_sources(research.passages):
                echo(line)
        elif node == PLOT and values.get("plot_result"):
            outline = PlotResult.model_validate(values["plot_result"]).outline
            echo("")
            echo(f"Plot: {outline.title}: {outline.logline}")
            for number, beat in enumerate(outline.beats, start=1):
                echo(f"  {number}. {beat}")
            echo("")
            echo("Writing the script (writer and critic)...")
        elif node == REVIEW_NODE and not values.get("script_result"):
            echo("")
            echo("Revising the script with your notes (writer and critic)...")
        elif node == REVIEW_NODE:
            echo("")
            echo("Script approved. Writing the character bible...")
        elif node == BIBLE_NODE and values.get("storyboard_bible"):
            bible = CharacterBible.model_validate(values["storyboard_bible"]["bible"])
            echo("")
            for line in format_bible(bible):
                echo(line)
            echo("Drawing the storyboard: one shot writer per scene, in parallel...")
        elif node == SHOTS_NODE and values.get("storyboard_pieces"):
            for piece in values["storyboard_pieces"]:
                if piece.get("shots") is None:
                    echo(
                        f"  scene {piece['scene']}: the shot writer failed (round "
                        f"{piece['round']}); its earlier shots are kept"
                    )
                    continue
                echo(
                    f"  scene {piece['scene']}: {len(piece['shots']['shots'])} shot(s) drawn "
                    f"(round {piece['round']})"
                )
        elif node == MERGE_NODE and values.get("storyboard_rounds"):
            done = ContinuityRound.model_validate(values["storyboard_rounds"][-1])
            found = sum(len(p) for p in done.problems.values())
            if not found:
                echo(f"Continuity check, round {done.round}: passed")
            else:
                scenes = ", ".join(str(n) for n in done.problems)
                again = values.get("storyboard_next")
                echo(
                    f"Continuity check, round {done.round}: {found} problem(s) in scene(s) "
                    f"{scenes}" + ("; sending them back to their shot writers" if again else "")
                )
        elif node == STORYBOARD_REVIEW_NODE and not values.get("storyboard_result"):
            echo("")
            echo("Revising the storyboard with your notes...")
        elif node == KEYFRAMES_START_NODE and values.get("keyframes_work"):
            work = KeyframesWork.model_validate(values["keyframes_work"])
            cfg = work.config
            echo("")
            echo(
                f"Storyboard approved. Keyframes for {len(work.shots)} shot(s): "
                f"{cfg.references_per_character} reference image(s) per character, "
                f"{cfg.candidates} candidate(s) per shot, at most {cfg.max_attempts} "
                f"attempt(s), {work.width}x{work.height}; dollar ceiling "
                f"{'$' + work.max_dollars if work.max_dollars else 'none'}"
            )
        elif node == AUDIO and values.get("audio_result"):
            audio = AudioResult.model_validate(values["audio_result"])
            echo(
                f"Audio: {len(audio.lines)} narration line(s), "
                f"{'music' if audio.music else 'no music'}; timeline {audio.timing.total_s:.2f} s "
                f"(storyboard {audio.timing.storyboard_s} s); {audio.generated} generated, "
                f"{audio.cache_hits} from the cache"
            )
        elif node == CLIPS and values.get("clips_result"):
            clips = ClipsResult.model_validate(values["clips_result"])
            paid = sum(c.route == "paid" for c in clips.clips)
            echo(
                f"Clips: {len(clips.clips)} ({paid} paid image-to-video, "
                f"{len(clips.clips) - paid} Ken-Burns); {clips.generated} generated, "
                f"{clips.cache_hits} from the cache"
            )
        elif node == ASSEMBLE and values.get("assemble_result"):
            done = AssembleResult.model_validate(values["assemble_result"])
            echo(f"Assembled: {done.path}")

    def show_brief(self, result: InterviewResult) -> None:
        assert result.brief is not None
        self.brief = True
        self.echo("")
        self.echo(
            f"Interview complete: {result.questions_asked} questions asked; fields left to "
            f"us: {', '.join(result.defaulted) or 'none'}"
        )
        self.echo("Brief (validated):")
        self.echo(result.brief.model_dump_json(indent=2))


# --------------------------------------------------------------------------- run / resume


@dataclass
class RunOptions:
    run_id: str | None = None
    """None: start a new run on ``request``; else resume this run."""
    request: str = ""
    provider: str | None = None
    """None on resume: the provider / model the run was started with."""
    model: str | None = None
    base_url: str | None = None
    references: Sequence[Path] = ()
    """The user's reference files (new runs only)."""
    max_dollars: Decimal | None = DEFAULT_RUN_DOLLARS
    """The run's dollar ceiling (a new run records it; on resume None keeps the run's own,
    a value replaces it for this process)."""
    research_mode: ResearchMode = DEFAULT_RESEARCH_MODE
    """A new run's research mode (a resumed run keeps its own)."""


async def run_pipeline(opts: RunOptions, echo: Echo, ask: Ask) -> int:
    """Everything ``run`` and ``resume`` do; returns the exit code."""
    new = opts.run_id is None
    if new and not opts.request.strip():
        echo("error: the request is empty")
        return EXIT_CONFIG
    if new and opts.provider != OFFLINE_PROVIDER and not _has_ml():
        echo(f"error: {ML_HINT}")
        return EXIT_CONFIG
    if new and opts.provider != OFFLINE_PROVIDER and not _has_media():
        echo(f"error: {MEDIA_HINT}")
        return EXIT_CONFIG
    run_id = opts.run_id or new_id("run-")
    try:
        documents = _load_references(opts.references, run_id) if new else []
    except (OSError, ValueError) as exc:
        echo(f"error: cannot read a reference file: {exc}")
        return EXIT_CONFIG
    if new:
        echo(f"Run id: {run_id}")
    async with AsyncExitStack() as cleanup:
        try:
            saver = await cleanup.enter_async_context(postgres_checkpointer())
        except (ValueError, OSError, psycopg.Error) as exc:
            echo(f"error: cannot open the checkpoint database: {_first_line(exc)}")
            echo(f"Hint: `docker compose up -d db` and set {DATABASE_URL_ENV}.")
            return EXIT_CONFIG
        try:
            lease = await cleanup.enter_async_context(hold_run(saver, run_id))
        except ThreadBusyError as exc:
            echo(f"error: {exc}")
            return EXIT_BUSY
        return await _run_held(opts, run_id, documents, saver, lease, cleanup, echo, ask)
    raise AssertionError("unreachable")  # pragma: no cover (the stack does not swallow)


async def _run_held(
    opts: RunOptions,
    run_id: str,
    documents: list[Document],
    saver: Any,
    lease: RunLease,
    cleanup: AsyncExitStack,
    echo: Echo,
    ask: Ask,
) -> int:
    new = opts.run_id is None
    try:
        opened = await open_run(
            cleanup,
            saver,
            lease,
            new=new,
            provider=opts.provider,
            model=opts.model,
            base_url=opts.base_url,
            documents=documents,
            echo=echo,
            say=_say,
            max_dollars=opts.max_dollars,
        )
    except RunSetupError as exc:
        echo(f"error: {exc}")
        return EXIT_CONFIG
    ledger, artifacts, files = opened.ledger, opened.artifacts, opened.files
    mode = opts.research_mode if new else (await opened.pipeline.state(run_id)).research_mode
    try:
        check_research_model(opened.pipeline.model, mode)
    except RunSetupError as exc:
        echo(f"error: {exc}")
        return EXIT_CONFIG
    shown = _Shown(echo)
    run = opened.pipeline.run(lease, on_update=shown.update)

    try:
        if new:
            echo(f"Request: {opts.request}")
            state = await run.start(
                opts.request,
                model=opened.model_ref,
                files=str(files),
                reference_source_ids=opened.references,
                max_dollars=str(opts.max_dollars) if opts.max_dollars is not None else "",
                research_mode=opts.research_mode,
            )
        else:
            state = await run.state()
            if state.stopped:
                echo("The last step did not finish (the process stopped); continuing it.")
        stalls = 0
        while not state.finished:
            if state.pause is None:
                stalls += 1
                if stalls > 1:
                    echo("error: the run made no progress when continued")
                    return EXIT_STOPPED
                state = await run.proceed()
                continue
            stalls = 0
            answer = handle_pause(state.pause, echo, ask)
            if answer is None:
                echo("")
                echo(f"No answer (end of input). The run is saved: showrunner resume {run_id}")
                return EXIT_NO_ANSWER
            state = await run.answer(state.pause, answer)
    except UnsupportedPauseError as exc:
        echo(f"error: {exc}")
        return EXIT_STOPPED
    except BudgetStopped as exc:
        where = "in" if exc.started else "before"
        echo(f"Budget reached: the run stopped {where} the {exc.stage} stage ({exc.trip})")
        echo(
            f"The run is saved at its last step: showrunner resume {run_id} "
            "--max-dollars <higher ceiling>"
        )
        _print_run_cost(echo, ledger, run_id)
        await _print_budgets(echo, opened.pipeline.budgets, run)
        return EXIT_BUDGET
    except (
        InterviewError,
        PlotError,
        ScriptError,
        StoryboardError,
        StageInputError,
        LLMError,
        UnsupportedMediaRequest,
        PricingError,
        RuntimeError,  # also an image model or scorer that failed to load or ran out of memory
    ) as exc:
        echo(f"error: a stage failed: {_clean(str(exc))}")
        echo(f"The run is saved at its last step: showrunner resume {run_id}")
        _print_run_cost(echo, ledger, run_id)
        return EXIT_STOPPED
    except (KeyboardInterrupt, asyncio.CancelledError):
        echo("")
        echo(f"Interrupted. The run is saved: showrunner resume {run_id}")
        raise
    code = _print_result(echo, state, shown)
    result = state.keyframes
    if result is not None:
        code = code or await _finish_keyframes(echo, result, ledger, artifacts, files)
    _print_run_cost(echo, ledger, run_id)
    await _print_budgets(echo, opened.pipeline.budgets, run)
    echo(f"Trace: showrunner trace {run_id}   (spans in {trace_file(files)})")
    if state.assembly is not None:
        _print_video(echo, state.assembly, ledger, run_id, state.audio)
    return code


def format_video(done: AssembleResult, audio: AudioResult | None = None) -> list[str]:
    """The finished short: where it is, how long, its streams, its manifest."""
    lines = [
        f"Finished video: {done.path}",
        f"  {done.duration_s:.2f} s (timeline {done.planned_s:.2f} s), {done.width}x"
        f"{done.height}, {done.fps} fps, {done.video_streams} video + {done.audio_streams} "
        f"audio stream(s), {done.size_bytes / 1e6:.1f} MB"
        + (", from the job table" if done.cache_hit else ""),
        f"  manifest: {done.manifest}",
    ]
    if audio is not None:
        longer = audio.timing.total_s - audio.timing.storyboard_s
        if longer > 0:
            lines.append(f"  {longer:.2f} s longer than the storyboard: the narration needed it")
        if audio.music is None and audio.music_note:
            lines.append(f"  no music: {audio.music_note}")
    return lines


def _print_video(
    echo: Echo, done: AssembleResult, ledger: Ledger, run_id: str, audio: AudioResult | None
) -> None:
    echo("")
    for line in format_video(done, audio):
        echo(line)
    totals = ledger.totals(run_id=run_id)
    exact = format(totals.cost_total.normalize(), "f") if totals.cost_total else "0"
    echo(f"Video: {done.path} ({done.duration_s:.2f} s); run cost ${exact}")


def format_budgets(budgets: RunBudgets, run_id: str, ceiling: Decimal | None) -> list[str]:
    """Spent against the ceilings, per stage and for the run (from the ledger)."""

    def money(value: Decimal) -> str:
        return f"${format(value.normalize(), 'f') if value else '0'}"

    def against(used: str, limit: Any, fmt: Any = str) -> str:
        return f"{used} / {fmt(limit) if limit is not None else '-'}"

    ledger = budgets.ledger
    rows = [("stage", "model calls", "tokens", "dollars", "time per step")]
    for stage, budget in budgets.stages.items():
        t = ledger.totals(run_id=run_id, stage=stage)
        rows.append(
            (
                stage,
                against(str(t.calls - t.media_calls), budget.max_turns)
                + (f" (+{t.media_calls} media)" if t.media_calls else ""),
                against(f"{t.tokens.total:,}", budget.max_tokens, lambda v: f"{v:,}"),
                against(money(t.cost_total), budget.max_dollars, money),
                f"<= {budget.max_seconds:g} s" if budget.max_seconds is not None else "-",
            )
        )
    t = ledger.totals(run_id=run_id)
    rows.append(
        (
            "run",
            str(t.calls),
            against(f"{t.tokens.total:,}", budgets.max_tokens, lambda v: f"{v:,}"),
            against(money(t.cost_total), ceiling, money),
            "-",
        )
    )
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["Budget (spent / ceiling, from the ledger)"]
    lines += [
        "  " + "  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows
    ]
    return lines


async def _print_budgets(echo: Echo, budgets: RunBudgets, run: Any) -> None:
    state = await run.state()
    for line in format_budgets(budgets, run.run_id, budgets.ceiling(state.values)):
        echo(line)


def _print_result(echo: Echo, state: RunState, shown: _Shown) -> int:
    interview = state.interview
    assert interview is not None
    code = EXIT_OK
    if interview.brief is None:
        echo("")
        missing = "; ".join(p.message for p in interview.missing)
        echo(
            f"Interview INCOMPLETE after {interview.questions_asked} questions (the question "
            f"cap); still missing: {missing}"
        )
        code = EXIT_CHECK_FAILED
    else:
        if not shown.brief:
            shown.show_brief(interview)
        script = state.script
        assert script is not None
        revisions = sum(r.decision == "revise" for r in script.reviews)
        echo("")
        echo(f"Approved script (version {script.version}, after {revisions} revision(s)):")
        for line in format_script(script.script):
            echo(line)
        echo(f"Total: {script.script.total_duration_s} s")
        echo("Sources:")
        for line in format_sources(script.sources):
            echo(line)
        storyboard = state.storyboard
        echo("")
        if storyboard is None:  # a run that ended before the storyboard stage existed
            echo("No storyboard: this run finished before the pipeline had a storyboard stage.")
        else:
            revisions = sum(r.decision == "revise" for r in storyboard.reviews)
            echo(
                f"Approved storyboard (version {storyboard.version}, after {revisions} "
                "revision(s)):"
            )
            for line in format_storyboard(storyboard.storyboard, script.script.scenes):
                echo(line)
            board = storyboard.storyboard
            echo(f"Total: {len(board.shots)} shots, {board.shot_list.total_duration_s} s")
    return code


def format_keyframes(work: KeyframesWork) -> list[str]:
    """A keyframes pass as text lines: per shot the gate result, attempts and scores."""
    shots = work.shots
    passed = [s for s in shots if s.status == "passed"]
    retried = sum(1 for s in passed if (s.accepted_attempt or 1) > 1)
    lines = [
        f"Keyframes (pass {work.pass_number}): {len(shots)} shot(s): {len(passed)} passed the "
        f"gate ({retried} after a prompt revision), "
        f"{sum(s.status == 'failed' for s in shots)} kept as the best failing candidate, "
        f"{sum(s.status == 'no_keyframe' for s in shots)} without a keyframe"
    ]
    label = {"passed": "passed", "failed": "FAILED", "no_keyframe": "none", "pending": "?"}
    for s in shots:
        cand = s.candidate(s.accepted) if s.accepted else None
        scores = cand.scores if cand is not None else None
        parts = []
        if scores:
            parts.append(f"alignment {scores['alignment']:.3f}")
            parts += [f"{c['name']} {c['ratio']:.2f}x" for c in scores.get("characters") or []]
            if scores.get("style"):
                parts.append(f"style {scores['style']['ratio']:.2f}x")
            parts.append(f"aesthetic {scores['aesthetic']:.2f}")
        extras = f"; extras: {', '.join(s.extras)}" if s.extras else ""
        lines.append(
            f"  {s.id}  {label[s.status]:<6}  attempt {s.accepted_attempt or '-'}/"
            f"{len(s.attempts)}  {', '.join(parts) or '-'}{extras}"
        )
    images = work.generated + work.cache_hits
    lines.append(
        f"Images this pass: {images} ({work.generated} generated by the image model, "
        f"{work.cache_hits} from the job table); prompt revisions: {work.revision_calls} "
        "LLM call(s)"
    )
    if work.budget_trip:
        lines.append(f"Budget reached: {work.budget_trip}")
    return lines


async def _finish_keyframes(
    echo: Echo, work: KeyframesWork, ledger: Ledger, artifacts: ArtifactStore, files: Path
) -> int:
    """Print a finished keyframes pass, its own ledger totals and its contact sheet; the
    exit code (EXIT_BUDGET when the budget stopped it, else 0)."""
    echo("")
    for line in format_keyframes(work):
        echo(line)
    totals = ledger.group_by("label:keyframes_pass", run_id=work.run_id).get(
        (str(work.pass_number),)
    )
    if totals is not None:
        exact = format(totals.cost_total.normalize(), "f") if totals.cost_total else "0"
        echo(
            f"Ledger, keyframes pass {work.pass_number}: ${exact}; {totals.media_calls} image "
            f"provider call(s), {totals.cache_hits} cache hit(s), "
            f"{totals.calls - totals.media_calls} LLM call(s)"
        )
    sheet = await write_contact_sheet(
        work,
        artifacts,
        contact_sheet_dir(files, work.run_id, work.pass_number),
        title=f"Keyframes: {work.run_id}",
    )
    echo(f"Contact sheet: {sheet}")
    return EXIT_BUDGET if work.budget_trip else EXIT_OK


def _print_run_cost(echo: Echo, ledger: Ledger, run_id: str) -> None:
    """The run's calls in every process so far (the ledger file is continued)."""
    echo("")
    echo(f"Cost of run {run_id} (from the ledger, all processes)")
    echo(ledger.render_summary(run_id))
    totals = ledger.totals(run_id=run_id)
    exact = format(totals.cost_total.normalize(), "f") if totals.cost_total else "0"
    complete = "" if totals.cost_complete else " (INCOMPLETE: some calls have no price)"
    echo(f"Run cost: ${exact} ({totals.calls} model calls){complete}")


def _gpu_env() -> None:
    """Before torch initialises CUDA: let its allocator grow segments instead of
    fragmenting (the image model runs within ~100 MiB of an 8 GB card)."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _run_command(opts: RunOptions) -> None:
    _gpu_env()
    try:
        code = asyncio.run(run_pipeline(opts, _say, read_answer))
    except KeyboardInterrupt:
        raise typer.Exit(EXIT_INTERRUPTED) from None
    raise typer.Exit(code)


ModelOption = Annotated[
    str | None, typer.Option(help="Model id (default: the provider's cheap tier).")
]
BaseUrlOption = Annotated[
    str | None, typer.Option(help="Override the provider's base URL (local hosts).")
]


@app.command("run")
def run(
    request: Annotated[str, typer.Argument(help="What the video should be.")],
    provider: Annotated[
        RunProvider,
        typer.Option(
            "--provider",
            "-p",
            help="Which provider runs the stages ('offline': the deterministic test model).",
        ),
    ],
    model: ModelOption = None,
    base_url: BaseUrlOption = None,
    reference: Annotated[
        list[Path] | None,
        typer.Option(
            "--reference",
            help="Your own reference material (.txt / .md) for the research stage; repeatable.",
        ),
    ] = None,
    max_dollars: Annotated[
        str,
        typer.Option(
            help="The run's dollar ceiling, checked before every image and prompt revision."
        ),
    ] = str(DEFAULT_RUN_DOLLARS),
    research: Annotated[
        ResearchOption,
        typer.Option(
            "--research",
            help=(
                "Research stage: 'fixed' searches built from the brief, or 'agent': a "
                "tool-using agent chooses its own searches (needs a model with tool calling)."
            ),
        ),
    ] = _DEFAULT_RESEARCH,
) -> None:
    """Start a pipeline run: interview, research, plot, script, storyboard, approvals.

    Prints the run id, asks each interview question (answers from the terminal, or one
    line per answer from stdin when it is not a TTY), retrieves reference passages,
    outlines the plot, writes the script with a writer/critic loop and asks you to
    approve it or send it back with notes, then draws the storyboard (character bible and
    shots, one shot writer per scene, checked for continuity) and asks the same; then
    makes the keyframes (references, candidates, scores, gate, prompt revisions) and
    prints the approved script and storyboard, the keyframes, the contact sheet's path
    and the run's cost with what each stage spent against its ceilings. Exit codes: 0
    keyframes made, 2 configuration error, 3 a budget ceiling stopped the run (resume it
    with a higher --max-dollars) or the keyframes, 4 a stage failed or an unsupported
    pause (the run is saved), 6 interview incomplete (question cap), 7 the run is held by
    another process, 8 input ended at a pause (the run is saved), 130 interrupted (the
    run is saved)."""
    _run_command(
        RunOptions(
            request=request,
            provider=provider.value,
            model=model,
            base_url=base_url,
            references=reference or [],
            max_dollars=_dollars(max_dollars),
            research_mode="agent" if research is ResearchOption.AGENT else "fixed",
        )
    )


def _dollars(text: str) -> Decimal:
    """A ``--max-dollars`` value (exits with EXIT_CONFIG when it is not a number >= 0)."""
    try:
        dollars = Decimal(text)
    except InvalidOperation:
        dollars = Decimal("NaN")
    if not dollars.is_finite() or dollars < 0:
        typer.echo(f"error: --max-dollars must be a non-negative number, got {text!r}")
        raise typer.Exit(EXIT_CONFIG)
    return dollars


@app.command("keyframes")
def keyframes(
    run_id: Annotated[str, typer.Argument(help="A run whose keyframes are done.")],
) -> None:
    """Run the keyframes stage again on a finished run's approved storyboard.

    Replays the first pass: the same requests (its revised prompts are reused, so no LLM
    call) and its scores (so no scorer call); with unchanged inputs every image is a
    cache hit of the job table, the image model is never called and the pass costs $0.
    Prints the pass's summary, its ledger totals (labelled keyframes_pass=<n>) and writes
    its contact sheet. Exit codes as for `run`."""
    _gpu_env()
    try:
        code = asyncio.run(run_keyframes_pass(run_id, _say))
    except KeyboardInterrupt:
        raise typer.Exit(EXIT_INTERRUPTED) from None
    raise typer.Exit(code)


async def run_keyframes_pass(run_id: str, echo: Echo) -> int:
    """Everything ``keyframes`` does; returns the exit code."""
    async with AsyncExitStack() as cleanup:
        try:
            saver = await cleanup.enter_async_context(postgres_checkpointer())
        except (ValueError, OSError, psycopg.Error) as exc:
            echo(f"error: cannot open the checkpoint database: {_first_line(exc)}")
            return EXIT_CONFIG
        try:
            await cleanup.enter_async_context(hold_run(saver, run_id))
        except ThreadBusyError as exc:
            echo(f"error: {exc}")
            return EXIT_BUSY
        try:
            done = await keyframes_pass(cleanup, saver, run_id, echo=echo, say=_say)
        except RunSetupError as exc:
            echo(f"error: {exc}")
            return EXIT_CONFIG
        except (UnsupportedMediaRequest, PricingError, LLMError, RuntimeError) as exc:
            if isinstance(exc, BudgetStopped):
                echo(f"Budget reached: the pass stopped in the {exc.stage} stage ({exc.trip})")
                return EXIT_BUDGET
            echo(f"error: the keyframes pass failed: {_clean(str(exc))}")
            return EXIT_STOPPED
        work, ledger = done.work, done.ledger
        code = await _finish_keyframes(echo, work, ledger, done.artifacts, done.files)
        if done.media is not None:
            totals = ledger.group_by("label:media_pass", run_id=run_id).get(
                (str(work.pass_number),)
            )
            exact = (
                format(totals.cost_total.normalize(), "f") if totals and totals.cost_total else "0"
            )
            media = done.media
            made = media.audio.generated + media.clips.generated + (not media.video.cache_hit)
            hits = media.audio.cache_hits + media.clips.cache_hits + media.video.cache_hit
            echo(
                f"Media pass {work.pass_number}: ${exact}; {made} media job(s) generated, "
                f"{hits} from the job table"
            )
            for line in format_video(media.video, media.audio):
                echo(line)
        _print_run_cost(echo, ledger, run_id)
        return code
    raise AssertionError("unreachable")  # pragma: no cover


@app.command("resume")
def resume(
    run_id: Annotated[str, typer.Argument(help="The run id `showrunner run` printed.")],
    provider: Annotated[
        RunProvider | None,
        typer.Option("--provider", "-p", help="Override the provider the run was started with."),
    ] = None,
    model: ModelOption = None,
    base_url: BaseUrlOption = None,
    max_dollars: Annotated[
        str | None,
        typer.Option(
            help="A new dollar ceiling for the run (e.g. after it stopped on its budget; "
            "default: the run's own)."
        ),
    ] = None,
) -> None:
    """Continue a run from the checkpoint database in this process.

    A pending question or approval is shown again, a step that stopped (killed process,
    model error) is continued, a finished run's result is printed. Runs on the model the
    run was started with unless --provider / --model say otherwise, and uses the run's own
    files (ledger, traces) wherever it is started. --max-dollars replaces the run's
    dollar ceiling for this process (pass it again on a later resume until the stage that
    stopped has finished). Exit codes as for `run`."""
    _run_command(
        RunOptions(
            run_id=run_id,
            provider=provider.value if provider is not None else None,
            model=model,
            base_url=base_url,
            max_dollars=_dollars(max_dollars) if max_dollars is not None else None,
        )
    )


@app.command("mcp")
def mcp(
    provider: Annotated[
        RunProvider,
        typer.Option(
            "--provider",
            "-p",
            help="Which provider new runs use ('offline': the deterministic test model).",
        ),
    ],
    model: ModelOption = None,
    base_url: BaseUrlOption = None,
    max_dollars: Annotated[str, typer.Option(help="New runs' default dollar ceiling.")] = str(
        DEFAULT_RUN_DOLLARS
    ),
    files: Annotated[
        Path,
        typer.Option(help="Where new runs keep their files (ledger, images, traces)."),
    ] = RUNS_DIR,
    transport: Annotated[
        str, typer.Option(help="'stdio' (default) or 'http' (127.0.0.1 only).")
    ] = "stdio",
    port: Annotated[int, typer.Option(help="The HTTP port (with --transport http).")] = 8765,
) -> None:
    """Serve the studio as an MCP server (tools: start_run, get_run, answer_question,
    review, continue_run, run_keyframes_pass, list_keyframes, get_keyframe; see
    serve/mcp_server.py). Runs are the same as `run`'s (database, lease, ledger, files).
    Progress goes to stderr. Exit codes: 2 configuration error."""
    from serve.mcp_server import serve

    try:
        dollars = Decimal(max_dollars)
    except InvalidOperation:
        dollars = Decimal("NaN")
    if not dollars.is_finite() or dollars < 0:
        typer.echo(f"error: --max-dollars must be a non-negative number, got {max_dollars!r}")
        raise typer.Exit(EXIT_CONFIG)
    if transport not in ("stdio", "http"):
        typer.echo(f"error: --transport must be 'stdio' or 'http', got {transport!r}", err=True)
        raise typer.Exit(EXIT_CONFIG)
    _gpu_env()
    try:
        asyncio.run(
            serve(
                provider=provider.value,
                model=model,
                base_url=base_url,
                max_dollars=dollars,
                files_dir=files,
                transport="http" if transport == "http" else "stdio",
                port=port,
            )
        )
    except RunSetupError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_CONFIG) from None
    except KeyboardInterrupt:
        raise typer.Exit(EXIT_INTERRUPTED) from None


@app.command("serve")
def serve_api(
    provider: Annotated[
        RunProvider,
        typer.Option(
            "--provider",
            "-p",
            help="Which provider new runs use ('offline': the deterministic test model).",
        ),
    ],
    model: ModelOption = None,
    base_url: BaseUrlOption = None,
    max_dollars: Annotated[str, typer.Option(help="New runs' default dollar ceiling.")] = str(
        DEFAULT_RUN_DOLLARS
    ),
    files: Annotated[
        Path,
        typer.Option(help="Where new runs keep their files (ledger, images, traces)."),
    ] = RUNS_DIR,
    host: Annotated[str, typer.Option(help="The address to bind (default: localhost only).")] = (
        "127.0.0.1"
    ),
    port: Annotated[int, typer.Option(help="The HTTP port.")] = 8000,
    allow_remote: Annotated[
        bool,
        typer.Option(
            "--allow-remote",
            help="Allow a non-loopback --host. There is NO authentication: anyone who can "
            "reach the port can start runs and spend the run budgets.",
        ),
    ] = False,
    public: Annotated[
        bool,
        typer.Option(
            "--public",
            help="The public demo mode: visitors can only replay the recordings; live runs "
            "need the operator token (SHOWRUNNER_OPERATOR_TOKEN, sent as 'Authorization: "
            "Bearer ...') and the provider's key, under the global spend cap. May bind any "
            "--host.",
        ),
    ] = False,
    recordings: Annotated[
        Path | None,
        typer.Option(
            envvar="SHOWRUNNER_RECORDINGS",
            help="The recorded demo runs (default: demo/recordings of this checkout).",
        ),
    ] = None,
    day_cap: Annotated[
        str,
        typer.Option(
            envvar="SHOWRUNNER_DAY_CAP_DOLLARS",
            help="--public: dollars all live runs may spend per UTC day (from the ledgers).",
        ),
    ] = str(DEFAULT_CAPS.day_dollars),
    total_cap: Annotated[
        str,
        typer.Option(
            envvar="SHOWRUNNER_TOTAL_CAP_DOLLARS",
            help="--public: dollars all live runs may spend in total (from the ledgers).",
        ),
    ] = str(DEFAULT_CAPS.total_dollars),
    max_live_runs: Annotated[
        int,
        typer.Option(
            envvar="SHOWRUNNER_MAX_LIVE_RUNS",
            min=1,
            max=8,
            help="--public: live actions running at the same time.",
        ),
    ] = DEFAULT_CAPS.max_live_runs,
) -> None:
    """Serve the web API, its live event stream (SSE) and the UI at http://HOST:PORT/
    (see serve/api.py). Runs are the same as `run`'s (database, lease, ledger, files).
    Without --public there is no authentication: it binds to 127.0.0.1 unless --host and
    --allow-remote say otherwise. With --public it serves the recorded demo runs to
    anyone and nothing else without the operator token (serve/public.py). Exit codes: 2
    configuration error."""
    from serve.api import is_local, serve

    dollars = _dollars(max_dollars)
    caps = SpendCaps(
        day_dollars=_dollars(day_cap),
        total_dollars=_dollars(total_cap),
        max_live_runs=max_live_runs,
    )
    if not is_local(host) and not public:
        if not allow_remote:
            typer.echo(
                f"error: --host {host} is not a loopback address and the API has no "
                "authentication; pass --allow-remote to bind it anyway",
                err=True,
            )
            raise typer.Exit(EXIT_CONFIG)
        typer.echo(
            f"WARNING: binding {host}:{port} with NO authentication: anyone who can reach "
            "it can start runs and spend their budgets.",
            err=True,
        )
    _gpu_env()
    try:
        asyncio.run(
            serve(
                provider=provider.value,
                model=model,
                base_url=base_url,
                max_dollars=dollars,
                files_dir=files,
                host=host,
                port=port,
                recordings_dir=recordings,
                public=public,
                caps=caps,
            )
        )
    except RunSetupError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_CONFIG) from None
    except KeyboardInterrupt:
        raise typer.Exit(EXIT_INTERRUPTED) from None


@app.command("trace")
def trace(run_id: Annotated[str, typer.Argument(help="The run id.")]) -> None:
    """Print a run's trace as a text tree, from the run's local trace file.

    The file is the one the run recorded at its start (looked up in the checkpoint
    database when SHOWRUNNER_DATABASE_URL is set), else runs/traces.jsonl here."""
    path = trace_file(RUNS_DIR)
    if os.environ.get(DATABASE_URL_ENV):
        path = asyncio.run(_trace_path(run_id)) or path
    if not path.exists():
        typer.echo(f"error: no trace file at {path}")
        if any(os.environ.get(v) for v in _OTLP_VARS):
            typer.echo("Note: an OTLP endpoint is set, so spans went there, not to the file.")
        raise typer.Exit(EXIT_CONFIG)
    text = render_trace(read_spans_jsonl(path), run_id=run_id)
    if not text:
        typer.echo(f"error: no spans of run {run_id!r} in {path}")
        raise typer.Exit(EXIT_CONFIG)
    typer.echo(terminal_safe(text))


async def _trace_path(run_id: str) -> Path | None:
    """The trace file the run recorded at its start (None: unknown)."""
    try:
        async with postgres_checkpointer() as saver:
            stored = await saver.aget_tuple(run_config(run_id))
    except (OSError, psycopg.Error) as exc:
        typer.echo(f"Note: cannot read the run from the database ({_first_line(exc)})")
        return None
    files = stored.checkpoint["channel_values"].get("files") if stored else None
    return trace_file(Path(files)) if files else None


_OTLP_VARS = ("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_EXPORTER_OTLP_ENDPOINT")


# =========================================================================== providers


@app.command("providers")
def providers() -> None:
    """List providers, default models, API key presence, prices and rate-limit guesses."""
    table = default_price_table()
    header = ("provider", "cheap", "writing", "api key", "prices", "client RPM cap")
    rows: list[tuple[str, ...]] = [header]
    for name, spec in PROVIDERS.items():
        if spec.local:
            key = "not needed"
        else:
            present = next((v for v in spec.api_key_env if os.environ.get(v)), None)
            key = f"{present} set" if present else f"{' or '.join(spec.api_key_env)} missing"
        models = list(dict.fromkeys(spec.defaults.values()))
        if not models:
            prices = "n/a (no default model)"
        elif any(fp.provider == name for fp in table.free_providers):
            prices = "free (declared)"
        else:
            missing = table.missing([(name, m) for m in models])
            prices = "ok" if not missing else "MISSING: " + ", ".join(m.model for m in missing)
        rpm = spec.rate_limits.requests_per_minute if spec.rate_limits else None
        cap = f"{rpm:g} (guess)" if rpm else "none"
        rows.append(
            (
                name,
                spec.defaults.get(CHEAP, "-"),
                spec.defaults.get(WRITING, "-"),
                key,
                prices,
                cap,
            )
        )
    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    for r in rows:
        typer.echo("  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip())
    typer.echo(
        "client RPM cap: requests/minute the client allows itself; conservative guesses by "
        "the author, not the providers' published limits."
    )
    demo = ", ".join(p.value for p in DemoProvider)
    typer.echo("")
    typer.echo(f"agent-demo providers: {demo}. Bundled cassettes (--replay, repository checkout):")
    for p in DemoProvider:
        path = cassette_path(p.value)
        typer.echo(f"  {p.value}: {_cassette_source(path)}")


def _cassette_source(path: Path) -> str:
    try:
        cassette = CassetteTransport(path, mode="replay").cassette
    except (CassetteError, ValueError) as exc:
        if not path.exists():
            return f"missing ({path})"
        return f"unreadable ({str(exc).splitlines()[0]})"
    if cassette.source == "recorded":
        return f"recorded live {cassette.recorded_at or ''}".rstrip()
    return "authored from docs (not a live recording)"


# =========================================================================== eval + gate

EXIT_GATE_FAILED = 1
EXIT_REPLAY = 3
"""``eval``: a replay could not be answered from its cassette (a prompt or the code
changed): the message names what changed and the command that re-records it."""


@app.command("eval")
def eval_suite(
    suite: Annotated[str, typer.Option(help="The eval suite (only 'stage' exists).")] = "stage",
    tier: Annotated[str, typer.Option(help="The model tier (only 'cheap' exists).")] = "cheap",
    record: Annotated[
        bool,
        typer.Option(
            "--record",
            help="Run live on --model and write the cassettes (of --only, else of every eval).",
        ),
    ] = False,
    live: Annotated[
        bool, typer.Option("--live", help="Run every eval live on --model; write no cassette.")
    ] = False,
    only: Annotated[
        list[str] | None,
        typer.Option(help="With --record: record only this eval (repeatable); replay the rest."),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(help="With --record / --live: 'provider[/model]' (default: ollama)."),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(help="Directory for the results table (default: evals/results/)."),
    ] = None,
    reports: Annotated[
        Path | None, typer.Option(help="Also write each eval's full report into this directory.")
    ] = None,
) -> None:
    """Run the stage evals and write the results table (`stage-cheap.md` and `.json`).

    By default every eval is replayed from its cassette (evals/cassettes/stage-cheap/): no
    model is called, so the same cassettes always give the same table. Compare it with the
    baseline with `showrunner gate`. Exit codes: 0 table written; 2 bad option or
    configuration; 3 a replay could not be answered from its cassette (the message names
    the changed prompt and the command that re-records it)."""
    from evals.results import write_results
    from evals.suite import RESULTS_DIR, SUITE_EVALS, ReplayError, run_suite

    if suite != "stage" or tier != "cheap":
        typer.echo("error: only --suite stage --tier cheap exists", err=True)
        raise typer.Exit(EXIT_CONFIG)
    if record and live:
        typer.echo("error: --record and --live exclude each other", err=True)
        raise typer.Exit(EXIT_CONFIG)
    if (only and not record) or (model and not (record or live)):
        typer.echo("error: --only needs --record; --model needs --record or --live", err=True)
        raise typer.Exit(EXIT_CONFIG)
    recorded = (only or list(SUITE_EVALS)) if record else []
    try:
        results = asyncio.run(
            run_suite(record=recorded, live=live, model=model, reports_dir=reports)
        )
    except ReplayError as exc:
        typer.echo(f"replay failed: {exc}", err=True)
        raise typer.Exit(EXIT_REPLAY) from None
    except (ValueError, ConfigurationError, PricingError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(EXIT_CONFIG) from None
    md, js = write_results(results, out or RESULTS_DIR)
    typer.echo(md.read_text(encoding="utf-8").split("\n## Calls")[0])
    typer.echo(f"Results: {md}\n         {js}")


@app.command("gate")
def eval_gate(
    results: Annotated[
        Path | None,
        typer.Option(help="The results file (default: evals/results/stage-cheap.json)."),
    ] = None,
    baseline: Annotated[
        Path | None,
        typer.Option(help="The baseline (default: evals/baseline/stage-cheap.json)."),
    ] = None,
    update_baseline: Annotated[
        bool, typer.Option("--update-baseline", help="Write the baseline from the results file.")
    ] = False,
) -> None:
    """Compare a results table with the baseline; exit 1 on a regression.

    Prints every metric's baseline -> this run with its tolerance; a regression, a metric
    missing from the run or a changed fixed denominator fails. Improvements are reported
    with the command that makes the run the new baseline."""
    from evals.gate import BASELINE_PATH, compare, load_baseline, render_gate, write_baseline
    from evals.results import load_results
    from evals.suite import RESULTS_DIR

    results_path = results or RESULTS_DIR / "stage-cheap.json"
    baseline_path = baseline or BASELINE_PATH
    try:
        run = load_results(results_path)
    except (OSError, ValueError, KeyError) as exc:
        typer.echo(f"error: cannot read the results {results_path}: {exc}", err=True)
        raise typer.Exit(EXIT_CONFIG) from None
    if update_baseline:
        path = write_baseline(run, baseline_path)
        written = load_baseline(path)
        typer.echo(f"Baseline written: {path} ({len(written['metrics'])} gated metrics)")
        for name, why in (written.get("not_gated") or {}).items():
            typer.echo(f"  not gated: {name}: {why}")
        return
    try:
        base = load_baseline(baseline_path)
    except (OSError, ValueError) as exc:
        typer.echo(f"error: cannot read the baseline {baseline_path}: {exc}", err=True)
        raise typer.Exit(EXIT_CONFIG) from None
    verdict = compare(run, base)
    typer.echo(render_gate(verdict, results_path=results if results is not None else None))
    raise typer.Exit(EXIT_GATE_FAILED if verdict.failed else EXIT_OK)


def main() -> None:  # pragma: no cover - console script shim
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
