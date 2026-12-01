"""The pipeline CLI end to end: kill it anywhere, resume it anywhere; one cost, one trace.

Every step is the real ``showrunner`` console script in its own process, on the Postgres
checkpointer, the deterministic offline test model (``--provider offline``,
``serve/offline.py``) and the RAG fakes in the offline schemas, with answers piped
through stdin. The main run (directory A is where it starts, B is elsewhere):

1. A ``run --reference notes.md``: answers questions 1-2, SIGKILL while question 3 waits;
2. A ``resume``: question 3 again, answered, SIGKILL inside the next model call; while it
   hangs, another ``resume`` is refused by the lease;
3. B ``resume``: continues the stopped step, questions 4-8, research, plot, the script;
   SIGKILL while the approval of version 1 waits;
4. B ``resume``: version 1 again; "revise: ..."; SIGKILL inside the writer's call;
5. A ``resume``: continues the writer, version 2 shown, approved; the storyboard is drawn
   (bible, three shot writers); SIGKILL while the storyboard approval waits;
6. B ``resume``: the same storyboard again, approved; script, storyboard and cost printed;
7. B ``resume`` of the finished run prints the result again, asking nothing;
8. B ``trace``: one trace for the whole run (the run's own trace file, found from B).

Plus: a SIGKILL inside the storyboard fan-out (one shot writer hanging, the others
finished) and a resume that runs only the unfinished writer; one Ctrl-C at a question
(piped and in a real terminal) exits 130 at once with the run saved, and a resume whose
ledger file is missing refuses to run.
"""

from __future__ import annotations

import asyncio
import filecmp
import os
import pty
import select
import signal
import subprocess
import sys
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path

import psycopg
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from psycopg import sql

from evals.trajectory import check_run
from kit.llm.ledger import JsonlSink, Ledger
from kit.runtime import (
    AGENT_LEDGER_LABELS,
    MediaJobStarted,
    postgres_checkpointer,
    read_events_jsonl,
    tracer_provider,
)
from serve.cli import (
    EXIT_BUSY,
    EXIT_CONFIG,
    EXIT_INTERRUPTED,
    EXIT_OK,
    JOB_SCHEMA_ENV,
    format_script,
    format_storyboard,
)
from serve.offline import (
    HANG_ENV,
    HANG_IMAGE_ENV,
    HANG_MEDIA_ENV,
    QUESTIONS,
    offline_model,
    offline_price_table,
)
from studio.graph import Pipeline, RunState, run_config
from studio.media.ffmpeg import has_ffmpeg
from studio.rag import FakeReranker, Retriever
from studio.schemas import CreativeBrief
from studio.stages.keyframes import REVISE_PROMPT, SUBJECT_PROMPT
from studio.stages.storyboard import SHOTS_PROMPT
from tests.postgres.support import DATABASE_URL, LINE_TIMEOUT_S, Worker, requires_postgres
from tests.unit.studio.stage_fakes import MemoryIndex

pytestmark = [
    requires_postgres,
    pytest.mark.skipif(not has_ffmpeg(), reason="the pipeline's clips and video need ffmpeg"),
    pytest.mark.timeout(240),
]

REQUEST = "A short film about a fox in winter."
ANSWERS = {
    "audience": "kids aged 6-9",
    "tone": "playful",
    "style_references": "Studio Ghibli, paper cut-out",
    "duration_s": "30 seconds",
    "aspect_ratio": "16:9",
    "characters": "Pip: a small red fox with a blue scarf",
    "must_have": "a snowy forest",
    "must_avoid": "none",
}
FIELDS = list(ANSWERS)
NOTES = "make the ending happier"
INTERVIEW_CALLS = 1 + 2 * len(FIELDS)
"""One extraction of the request, then per question: phrase it, extract the answer."""
SCENES = 3
"""The offline script of a 30-second brief with a three-beat outline has three scenes."""
SHOTS = 2 * SCENES
"""The offline storyboard: two shots per 10-second scene."""
REVISIONS = SCENES
"""The offline alignment fails each scene's second shot ("medium shot") once."""
IMAGES = 3 + 2 * SHOTS + 2 * REVISIONS
"""Keyframes: three references of Pip, two candidates per shot, two more per revision."""
SUBJECTS = 1
"""The keyframes stage names each bible character (Pip) for the detector once."""
TAIL_JOBS = SCENES + 1 + SHOTS + 1
"""The media tail: a narration line per scene (each has narration), the music, a clip per
shot, the assembly."""
MEDIA_JOBS = IMAGES + TAIL_JOBS
LLM_CALLS = INTERVIEW_CALLS + 1 + 2 + 2 + 1 + SCENES + SUBJECTS + REVISIONS
"""Interview, plot, writer + critic for version 1 and again for version 2, the
storyboard's bible and one shot writer per scene, the keyframes' subject call and prompt
revisions."""
EXPECTED_CALLS = LLM_CALLS + MEDIA_JOBS
"""Billed calls in the ledger: the LLM calls and the media provider calls."""
REFERENCE = "# Pip's moodboard\n\nPip the fox loves the blue hour when the snow glows.\n"

SHOWRUNNER = Path(sys.executable).with_name("showrunner")


@pytest.fixture(autouse=True)
def _job_schema(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A media job table of the test's own (dropped after it), so no test sees another's
    jobs."""
    schema = f"media_test_{uuid.uuid4().hex[:12]}"
    monkeypatch.setenv(JOB_SCHEMA_ENV, schema)
    yield
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))


def environment(
    hang: str | None = None, hang_image: str | None = None, hang_media: str | None = None
) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("OTEL_")}
    env["SHOWRUNNER_DATABASE_URL"] = DATABASE_URL
    for var, value in (
        (HANG_ENV, hang),
        (HANG_IMAGE_ENV, hang_image),
        (HANG_MEDIA_ENV, hang_media),
    ):
        env.pop(var, None)
        if value is not None:
            env[var] = value
    return env


class Cli(Worker):
    """One ``showrunner`` process with stdin piped."""

    def __init__(
        self,
        cwd: Path,
        *args: str,
        hang: str | None = None,
        hang_image: str | None = None,
        hang_media: str | None = None,
    ) -> None:
        super().__init__(
            subprocess.Popen(
                [str(SHOWRUNNER), *args],
                cwd=cwd,
                env=environment(hang, hang_image, hang_media),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )

    def answer(self, text: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(text + "\n")
        self.proc.stdin.flush()

    def question(self) -> tuple[int, str, str]:
        """Wait for the next question: (number, field, the whole line)."""
        line = self.wait_for("Question ")
        head, _, _ = line.partition(":")
        number = int(head.split()[1].split("/")[0])
        field = head.split("(")[1].rstrip(")")
        return number, field, line

    def approval(self) -> tuple[int, str]:
        """Wait for the next script approval: (version, the displayed block)."""
        head = self.wait_for("Script for approval: version ")
        start = len(self.lines) - 1
        self.wait_for('Type "approve"')
        version = int(head.removeprefix("Script for approval: version ").split()[0])
        return version, "\n".join(self.lines[start:])

    def storyboard(self) -> tuple[int, str]:
        """Wait for the next storyboard approval: (version, the displayed block)."""
        head = self.wait_for("Storyboard for approval: version ")
        start = len(self.lines) - 1
        self.wait_for('Type "approve"')
        version = int(head.removeprefix("Storyboard for approval: version ").split()[0])
        return version, "\n".join(self.lines[start:])

    def finish(self) -> str:
        """Close stdin, wait for the exit; the whole stdout."""
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        self.proc.wait(timeout=LINE_TIMEOUT_S)
        while True:  # drain what the reader thread still holds
            item = self._queue.get(timeout=LINE_TIMEOUT_S)
            if item is None:
                break
            self.lines.append(item)
        return "\n".join(self.lines)


def run_to_exit(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(SHOWRUNNER), *args],
        cwd=cwd,
        env=environment(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=LINE_TIMEOUT_S,
        check=False,
    )


def printed_brief(stdout: str) -> CreativeBrief:
    lines = stdout.splitlines()
    start = lines.index("Brief (validated):") + 1
    end = lines.index("}", start) + 1
    return CreativeBrief.model_validate_json("\n".join(lines[start:end]))


def printed_cost(stdout: str) -> tuple[Decimal, int]:
    line = next(x for x in stdout.splitlines() if x.startswith("Run cost: $"))
    dollars, _, rest = line.removeprefix("Run cost: $").partition(" (")
    return Decimal(dollars), int(rest.split()[0])


async def read_state(run_id: str) -> RunState:
    """The run as stored, read in this (test) process."""
    async with postgres_checkpointer(DATABASE_URL) as saver:
        reader = Pipeline(
            offline_model(),
            ledger=Ledger(table=offline_price_table(), index_labels=AGENT_LEDGER_LABELS),
            tracer=tracer_provider(exporter=InMemorySpanExporter()),
            checkpointer=saver,
            retriever=Retriever(MemoryIndex([]), FakeReranker()),  # never searched here
        )
        return await reader.state(run_id)


async def test_kill_anywhere_and_resume_from_anywhere(tmp_path: Path) -> None:
    home, elsewhere = tmp_path / "A", tmp_path / "B"
    home.mkdir()
    elsewhere.mkdir()
    (home / "notes.md").write_text(REFERENCE)
    shown: list[tuple[int, str, str]] = []  # every question displayed, in every process
    approvals: list[tuple[int, str]] = []  # every approval displayed

    # 1. start (with a reference file); two answers; SIGKILL while question 3 waits
    # fixed research: LLM_CALLS and the hang points count the other stages' calls
    first = Cli(
        home,
        "run",
        "--provider",
        "offline",
        "--research",
        "fixed",
        "--reference",
        "notes.md",
        REQUEST,
    )
    run_id = first.wait_for("Run id: ").removeprefix("Run id: ").strip()
    for _ in range(2):
        q = first.question()
        shown.append(q)
        first.answer(ANSWERS[q[1]])
    pending = first.question()
    shown.append(pending)
    first.kill()
    assert pending[0] == 3

    # 2. the same question again; answered; SIGKILL inside the next model call
    second = Cli(home, "resume", run_id, hang="1")
    second.wait_for(f"Resuming run {run_id}: {REQUEST}")
    again = second.question()
    shown.append(again)
    assert again == pending  # word for word
    second.answer(ANSWERS[again[1]])
    second.wait_for("OFFLINE MODEL: hanging in call 1")
    busy = run_to_exit(home, "resume", run_id)  # one runner per run: refused
    assert busy.returncode == EXIT_BUSY, (busy.stdout, busy.stderr)
    assert "already has an active run in another process" in busy.stdout
    second.kill()

    # 3. from another directory: the stopped step, questions 4-8, research, plot, script;
    #    SIGKILL while version 1 waits for approval
    third = Cli(elsewhere, "resume", run_id)
    third.wait_for("The last step did not finish (the process stopped); continuing it.")
    for _ in range(len(FIELDS) - 3):
        q = third.question()
        shown.append(q)
        third.answer(ANSWERS[q[1]])
    third.wait_for("Brief (validated):")
    third.wait_for("Research: ")
    third.wait_for("Writing the script")
    approvals.append(third.approval())
    third.kill()

    # 4. version 1 again; revise with notes; SIGKILL inside the writer's call
    fourth = Cli(elsewhere, "resume", run_id, hang="script/write")
    approvals.append(fourth.approval())
    fourth.answer(f"revise: {NOTES}")
    fourth.wait_for("Revising the script with your notes")
    fourth.wait_for("OFFLINE MODEL: hanging in call 1 (script/write)")
    fourth.kill()

    # 5. the writer's step continued; version 2 approved; the storyboard drawn; SIGKILL
    #    while its approval waits
    fifth = Cli(home, "resume", run_id)
    fifth.wait_for("The last step did not finish (the process stopped); continuing it.")
    approvals.append(fifth.approval())
    fifth.answer("approve")
    fifth.wait_for("Drawing the storyboard")
    fifth.wait_for("Continuity check, round 1: passed")
    board = fifth.storyboard()
    fifth.kill()

    # 6. the same storyboard shown again (no model call), approved
    sixth = Cli(elsewhere, "resume", run_id)
    again_board = sixth.storyboard()
    assert again_board == board
    sixth.answer("approve")
    out = sixth.finish()
    assert sixth.proc.returncode == EXIT_OK, (out, sixth.proc.stderr and sixth.proc.stderr.read())
    assert "Drawing the storyboard" not in out

    # Nothing asked twice: each question once, except the one pending at the first kill,
    # shown again identically; version 1 shown twice (killed at it), version 2 once.
    assert [n for n, _, _ in shown] == [1, 2, 3, 3, 4, 5, 6, 7, 8]
    assert [f for _, f, _ in shown] == [*FIELDS[:3], FIELDS[2], *FIELDS[3:]]
    assert all(line.endswith(QUESTIONS[f]) for _, f, line in shown)
    assert [v for v, _ in approvals] == [1, 1, 2]
    assert approvals[0][1] == approvals[1][1]

    # The checkpoint: every answer kept, the user's reference retrieved, version 2
    # approved, and it is the script that was shown.
    state = await read_state(run_id)
    assert state.finished
    interview = state.interview
    assert interview is not None
    assert [(qa.number, qa.field, qa.answer) for qa in interview.transcript] == [
        (i + 1, f, ANSWERS[f]) for i, f in enumerate(FIELDS)
    ]
    assert interview.brief is not None
    assert printed_brief("\n".join(third.lines)) == interview.brief
    assert state.files == str(home / "runs")
    assert state.values["reference_source_ids"] == [f"user:{run_id}/notes.md"]
    research = state.research
    assert research is not None
    assert [p.source_id for p in research.passages if p.user_supplied] == [
        f"user:{run_id}/notes.md"
    ]
    script = state.script
    assert script is not None
    assert script.version == 2
    assert [(r.version, r.decision, r.notes) for r in script.reviews] == [
        (1, "revise", NOTES),
        (2, "approve", None),
    ]
    block = "\n".join(format_script(script.script))
    assert block in approvals[2][1]  # approved = shown
    assert block not in approvals[0][1]
    assert NOTES in block
    assert f"Approved script (version 2, after 1 revision(s)):\n{block}" in out
    storyboard = state.storyboard
    assert storyboard is not None
    assert (storyboard.version, len(storyboard.drafts[0].rounds)) == (1, 1)
    drawn = "\n".join(format_storyboard(storyboard.storyboard, script.script.scenes))
    assert drawn in board[1]  # approved = shown
    assert f"Approved storyboard (version 1, after 0 revision(s)):\n{drawn}" in out
    assert {s.scene for s in storyboard.storyboard.shots} == set(range(1, SCENES + 1))

    # The printed cost is the ledger's, in the run's own files (A), whatever directory
    # each process ran in: every billed call once (the two calls killed mid-way were
    # never answered, so never billed).
    dollars, calls = printed_cost(out)
    assert not (elsewhere / "runs" / "ledger").exists()
    ledger = Ledger.restore(
        JsonlSink(home / "runs" / "ledger" / f"{run_id}.jsonl"),
        table=offline_price_table(),
        index_labels=AGENT_LEDGER_LABELS,
    )
    try:
        totals = ledger.totals(run_id=run_id)
        assert totals.calls == calls == EXPECTED_CALLS
        assert totals.media_calls == MEDIA_JOBS
        assert totals.cost_total == dollars
        assert dollars > 0
        media = sum(
            (e.cost.total for e in ledger.entries if e.media is not None and e.cost is not None),
            Decimal(0),
        )
        assert {e.stage for e in ledger.entries} == {
            "interview",
            "plot",
            "script",
            "storyboard",
            "keyframes",
            "audio",
            "clips",
            "assemble",
        }
    finally:
        ledger.close()

    # 7. a finished run just prints its result
    done = run_to_exit(elsewhere, "resume", run_id)
    assert done.returncode == EXIT_OK, (done.stdout, done.stderr)
    assert "Question " not in done.stdout
    assert "Script for approval" not in done.stdout
    assert "Storyboard for approval" not in done.stdout
    assert printed_brief(done.stdout) == interview.brief
    assert block in done.stdout
    assert drawn in done.stdout
    assert printed_cost(done.stdout) == (dollars, calls)

    # 8. one coherent trace for the whole run, found from the other directory
    traced = run_to_exit(elsewhere, "trace", run_id)
    assert traced.returncode == EXIT_OK, (traced.stdout, traced.stderr)
    tree = traced.stdout.splitlines()
    headers = [line for line in tree if line.startswith("trace ")]
    assert len(headers) == 1, traced.stdout
    assert f"run {run_id}" in headers[0]
    # the trace's cost is the ledger's for the LLM calls (media jobs are in the event log
    # and the ledger, not in the trace)
    assert headers[0].endswith(f"${dollars - media:.6f}")
    body = tree[1:]
    assert all(line.startswith("  ") for line in body)
    assert "not in this export" not in traced.stdout  # every parent span is present
    chats = sum(line.strip().startswith("chat offline-interview") for line in body)
    assert chats == LLM_CALLS
    agents = [line.split()[1] for line in body if line.startswith("  invoke_agent ")]
    assert agents.count("plot-outline") == 1
    assert agents.count("script-writer") == agents.count("script-critic") == 2
    assert agents.count("storyboard-bible") == 1
    for n in range(1, SCENES + 1):  # each shot writer is its own span, once
        assert agents.count(f"storyboard-scene-{n}") == 1
    assert agents.count("keyframes-revise") == REVISIONS
    assert agents.count("keyframes-subject") == SUBJECTS


def answer_everything(cli: Cli) -> None:
    """Answer every interview question, approve the script."""
    for _ in FIELDS:
        cli.answer(ANSWERS[cli.question()[1]])
    cli.approval()
    cli.answer("approve")


async def saved_pieces(run_id: str) -> list[tuple[str, int]]:
    """The shot writers' pieces saved as pending writes of the run's latest checkpoint:
    (task id, scene)."""
    async with postgres_checkpointer(DATABASE_URL) as saver:
        stored = await saver.aget_tuple(run_config(run_id))
    assert stored is not None
    writes = stored.pending_writes or []
    return [
        (task, piece["scene"])
        for task, channel, value in writes
        if channel == "storyboard_pieces"
        for piece in value
    ]


async def test_a_kill_inside_the_fan_out_reruns_only_the_unfinished_writer(
    tmp_path: Path,
) -> None:
    """SIGKILL while the second shot writer's call hangs and the other two have finished:
    their pieces are in the checkpoint's pending writes, so the resume runs (and pays for)
    only the hung writer; every scene's writer is billed once."""
    hang = f"{SHOTS_PROMPT}#2"
    first = Cli(  # fixed research: the hang point counts the other stages' calls
        tmp_path, "run", "--provider", "offline", "--research", "fixed", REQUEST, hang=hang
    )
    run_id = first.wait_for("Run id: ").removeprefix("Run id: ").strip()
    answer_everything(first)
    first.wait_for("Drawing the storyboard")
    hung = first.wait_for("OFFLINE MODEL: hanging in call ")
    assert hung.endswith(f"({SHOTS_PROMPT})")
    drawn = [first.wait_for("  scene ") for _ in range(SCENES - 1)]
    deadline = time.monotonic() + LINE_TIMEOUT_S
    while len(await saved_pieces(run_id)) < SCENES - 1:  # the finished writers' writes
        assert time.monotonic() < deadline, "the finished writers' pieces were never saved"
        await asyncio.sleep(0.1)
    first.kill()
    saved = await saved_pieces(run_id)
    assert len(saved) == SCENES - 1
    done_scenes = {scene for _, scene in saved}
    assert {f"  scene {n}: 2 shot(s) drawn (round 1)" for n in done_scenes} >= set(drawn)

    second = Cli(tmp_path, "resume", run_id)
    second.wait_for("The last step did not finish (the process stopped); continuing it.")
    (missing,) = set(range(1, SCENES + 1)) - done_scenes
    second.wait_for(f"  scene {missing}: 2 shot(s) drawn (round 1)")
    second.wait_for("Continuity check, round 1: passed")
    second.storyboard()
    second.answer("approve")
    out = second.finish()
    assert second.proc.returncode == EXIT_OK, out
    # (LangGraph replays the saved pieces' updates to the stream, so the resumed process
    # prints every scene's line; the ledger below shows that only the hung one ran.)

    ledger = Ledger.restore(
        JsonlSink(tmp_path / "runs" / "ledger" / f"{run_id}.jsonl"),
        table=offline_price_table(),
        index_labels=AGENT_LEDGER_LABELS,
    )
    try:
        writers = [e for e in ledger.entries if e.labels.get("prompt") == SHOTS_PROMPT]
        assert sorted(int(e.labels["scene"]) for e in writers) == list(range(1, SCENES + 1))
        assert int(writers[-1].labels["scene"]) == missing  # the resume's only writer call
        assert printed_cost(out)[1] == ledger.totals(run_id=run_id).calls == EXPECTED_CALLS - 2
    finally:
        ledger.close()
    state = await read_state(run_id)
    assert state.finished
    assert state.storyboard is not None
    assert {s.scene for s in state.storyboard.storyboard.shots} == set(range(1, SCENES + 1))


async def test_one_ctrl_c_at_a_question_exits_with_the_run_saved(tmp_path: Path) -> None:
    """Piped stdin: SIGINT while the CLI waits for an answer."""
    cli = Cli(tmp_path, "run", "--provider", "offline", REQUEST)
    run_id = cli.wait_for("Run id: ").removeprefix("Run id: ").strip()
    q = cli.question()
    cli.proc.send_signal(signal.SIGINT)
    cli.proc.wait(timeout=5)  # one Ctrl-C, promptly
    assert cli.proc.returncode == EXIT_INTERRUPTED
    cli.wait_for(f"Interrupted. The run is saved: showrunner resume {run_id}")
    again = Cli(tmp_path, "resume", run_id)
    assert again.question() == q
    again.kill()


def _read_until(fd: int, needle: bytes, buf: bytearray, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while needle not in buf:
        ready, _, _ = select.select([fd], [], [], max(0.0, deadline - time.monotonic()))
        if not ready:
            return False
        try:
            data = os.read(fd, 4096)
        except OSError:
            return False
        if not data:
            return False
        buf += data
    return True


def _ctrl_c_in_a_terminal(cwd: Path) -> tuple[int | None, str, str]:
    """Run the CLI in a pty, type Ctrl-C at the first question: (exit code within 5 s,
    run id, everything the terminal showed)."""
    pid, fd = pty.fork()
    if pid == 0:  # pragma: no cover - the child
        os.chdir(cwd)
        args = [str(SHOWRUNNER), "run", "-p", "offline", REQUEST]
        os.execve(str(SHOWRUNNER), args, environment())
    buf = bytearray()
    code = None
    try:
        assert _read_until(fd, b"> ", buf), bytes(buf)
        run_id = bytes(buf).split(b"Run id: ")[1].split()[0].decode()
        os.write(fd, b"\x03")
        deadline = time.monotonic() + 5
        while code is None and time.monotonic() < deadline:
            _read_until(fd, b"\x00", buf, timeout=0.2)  # drain the output
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                code = os.waitstatus_to_exitcode(status)
        _read_until(fd, b"\x00", buf, timeout=0.5)
    finally:
        if code is None:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
        os.close(fd)
    return code, run_id, bytes(buf).decode(errors="replace")


async def test_one_ctrl_c_in_a_terminal_exits_with_the_run_saved(tmp_path: Path) -> None:
    """A real pty: Ctrl-C typed at the question goes through the terminal driver."""
    code, run_id, shown = _ctrl_c_in_a_terminal(tmp_path)
    assert code == EXIT_INTERRUPTED, shown
    assert f"Interrupted. The run is saved: showrunner resume {run_id}" in shown
    state = await read_state(run_id)
    assert state.pause is not None
    assert state.pause.value["number"] == 1


async def test_a_resume_whose_ledger_file_is_missing_refuses_to_run(tmp_path: Path) -> None:
    cli = Cli(tmp_path, "run", "--provider", "offline", REQUEST)
    run_id = cli.wait_for("Run id: ").removeprefix("Run id: ").strip()
    q = cli.question()
    cli.kill()
    ledger = tmp_path / "runs" / "ledger" / f"{run_id}.jsonl"
    moved = tmp_path / "moved.jsonl"
    ledger.rename(moved)
    refused = run_to_exit(tmp_path / "runs", "resume", run_id)
    assert refused.returncode == EXIT_CONFIG, (refused.stdout, refused.stderr)
    assert f"the run's ledger file {ledger} is missing" in refused.stdout
    assert not ledger.exists()  # no empty ledger started in its place
    moved.rename(ledger)
    again = Cli(tmp_path, "resume", run_id)
    assert again.question() == q
    again.kill()


# =========================================================================== keyframes


def run_ledger(cwd: Path, run_id: str) -> Ledger:
    return Ledger.restore(
        JsonlSink(cwd / "runs" / "ledger" / f"{run_id}.jsonl"),
        table=offline_price_table(),
        index_labels=AGENT_LEDGER_LABELS,
    )


def approve_both(cli: Cli) -> None:
    answer_everything(cli)
    cli.storyboard()
    cli.answer("approve")


def assert_paid_once(ledger: Ledger, run_id: str) -> None:
    """Every media job (images, narration, music, clips, the video) charged exactly once
    in the run's ledger (no duplicate charge)."""
    media = [e for e in ledger.entries if e.media is not None and not e.cache_hit]
    paid = Counter(e.media.job_key for e in media if e.media is not None)
    assert len(paid) == MEDIA_JOBS
    assert set(paid.values()) == {1}, [k for k, n in paid.items() if n > 1]
    assert ledger.totals(run_id=run_id).media_calls == MEDIA_JOBS


@pytest.mark.parametrize(
    ("hang", "hang_image", "marker"),
    [
        (None, "5", "OFFLINE IMAGES: hanging in image 5"),  # the second candidate of shot 1
        (None, "2", "OFFLINE IMAGES: hanging in image 2"),  # a reference, after the subject
        (REVISE_PROMPT, None, "OFFLINE MODEL: hanging in call "),  # the first revision
        (f"{REVISE_PROMPT}#2", None, "OFFLINE MODEL: hanging in call "),  # one finished
    ],
    ids=["in-an-image-job", "in-a-reference", "in-the-first-revision", "in-the-second-revision"],
)
async def test_a_kill_during_keyframes_resumes_without_paying_twice(
    tmp_path: Path, hang: str | None, hang_image: str | None, marker: str
) -> None:
    """SIGKILL inside the keyframes stage (an image provider call that never returns, or
    a revision call), then ``resume``: the run finishes, every image job is charged once,
    and the event log passes the trajectory assertions."""
    first = Cli(tmp_path, "run", "--provider", "offline", REQUEST, hang=hang, hang_image=hang_image)
    run_id = first.wait_for("Run id: ").removeprefix("Run id: ").strip()
    approve_both(first)
    first.wait_for("Storyboard approved. Keyframes for 6 shot(s)")
    hung = first.wait_for(marker)
    first.kill()
    if hang is not None:
        assert hung.endswith(f"({hang.split('#')[0]})")
    ledger = run_ledger(tmp_path, run_id)
    try:
        before = ledger.totals(run_id=run_id).media_calls
    finally:
        ledger.close()
    assert 0 < before < IMAGES

    second = Cli(tmp_path, "resume", run_id)
    second.wait_for("The last step did not finish (the process stopped); continuing it.")
    out = second.finish()
    assert second.proc.returncode == EXIT_OK, out
    assert f"Keyframes (pass 1): {SHOTS} shot(s): {SHOTS} passed the gate" in out

    ledger = run_ledger(tmp_path, run_id)
    try:
        assert_paid_once(ledger, run_id)
        revisions = [e for e in ledger.entries if e.labels.get("prompt") == REVISE_PROMPT]
        # each revision billed once: the hung call was never answered, a finished one was
        # checkpointed before the next started
        assert len(revisions) == REVISIONS
        assert len({(e.labels["shot"], e.labels["attempt"]) for e in revisions}) == REVISIONS
        subjects = [e for e in ledger.entries if e.labels.get("prompt") == SUBJECT_PROMPT]
        assert len(subjects) == SUBJECTS  # named once, before the kill or after it
        events = read_events_jsonl(tmp_path / "runs" / "events" / f"{run_id}.jsonl")
        assert check_run(events, ledger.entries, Decimal("2.00")) == {
            "scored_before_accepted": [],
            "no_media_before_approval": [],
            "within_budget": [],
        }
    finally:
        ledger.close()
    if hang_image is not None:  # the hung job was left running and is reclaimed
        reasons = [e.reason for e in events if isinstance(e, MediaJobStarted)]
        assert reasons.count("reclaimed") == 1
        assert ("  sc01-sh01: 1 generated, 1 from the cache" in out) == (hang_image == "5")
    state = await read_state(run_id)
    assert state.finished
    assert state.keyframes is not None


async def test_a_second_keyframes_pass_hits_the_cache_and_costs_nothing(tmp_path: Path) -> None:
    cli = Cli(tmp_path, "run", "--provider", "offline", REQUEST)
    run_id = cli.wait_for("Run id: ").removeprefix("Run id: ").strip()
    approve_both(cli)
    out = cli.finish()
    assert cli.proc.returncode == EXIT_OK, out
    first = next(x for x in out.splitlines() if x.startswith("Ledger, keyframes pass 1:"))
    assert (
        f"{IMAGES} image provider call(s), 0 cache hit(s), {SUBJECTS + REVISIONS} LLM call(s)"
        in first
    )

    video = next(x for x in out.splitlines() if x.startswith("Video: "))
    first_video = Path(video.removeprefix("Video: ").split(" (")[0])
    assert first_video == tmp_path / "runs" / "videos" / run_id / "pass-1" / f"{run_id}.mp4"

    again = run_to_exit(tmp_path, "keyframes", run_id)
    assert again.returncode == EXIT_OK, (again.stdout, again.stderr)
    assert (
        f"Ledger, keyframes pass 2: $0; 0 image provider call(s), {IMAGES} cache hit(s), "
        "0 LLM call(s)"
    ) in again.stdout
    assert f"Media pass 2: $0; 0 media job(s) generated, {TAIL_JOBS} from the job table" in (
        again.stdout
    )
    second_video = tmp_path / "runs" / "videos" / run_id / "pass-2" / f"{run_id}.mp4"
    assert filecmp.cmp(second_video, first_video, shallow=False)  # the same bytes
    assert f"Images this pass: {IMAGES} (0 generated by the image model" in again.stdout
    sheet = tmp_path / "runs" / "keyframes" / run_id / "pass-2" / "index.html"
    assert sheet.exists()
    ledger = run_ledger(tmp_path, run_id)
    try:
        assert_paid_once(ledger, run_id)
        pass2 = [e for e in ledger.entries if e.labels.get("keyframes_pass") == "2"]
        assert len(pass2) == IMAGES
        assert all(e.cache_hit for e in pass2)
        tail2 = [e for e in ledger.entries if e.labels.get("media_pass") == "2"]
        assert len(tail2) == TAIL_JOBS
        assert all(e.cache_hit for e in tail2)
        events = read_events_jsonl(tmp_path / "runs" / "events" / f"{run_id}.jsonl")
        assert all(v == [] for v in check_run(events, ledger.entries, Decimal("2")).values())
    finally:
        ledger.close()
    # the pass changes nothing in the run itself
    state = await read_state(run_id)
    assert state.keyframes is not None
    assert state.keyframes.pass_number == 1


# =========================================================================== media tail


@pytest.mark.parametrize(
    ("hang_media", "stage"),
    [
        ("fake-speech#2", "audio"),  # the second narration line
        ("fake-music#1", "audio"),  # the music, after every line
        ("ken-burns#3", "clips"),  # the third clip
        ("assemble#1", "assemble"),  # the render of the finished short
    ],
    ids=["in-a-narration-line", "in-the-music", "in-a-clip", "in-the-assembly"],
)
async def test_a_kill_in_the_media_tail_resumes_without_paying_twice(
    tmp_path: Path, hang_media: str, stage: str
) -> None:
    """SIGKILL inside a media job of the audio, clips or assemble stage, then ``resume``:
    the run finishes with its video, every media job is charged once (the hung one was
    never answered, so never charged, and is reclaimed), the event log passes the
    trajectory assertions."""
    first = Cli(tmp_path, "run", "--provider", "offline", REQUEST, hang_media=hang_media)
    run_id = first.wait_for("Run id: ").removeprefix("Run id: ").strip()
    approve_both(first)
    first.wait_for(f"OFFLINE MEDIA: hanging in {hang_media.replace('#', ' call ')}")
    first.kill()
    ledger = run_ledger(tmp_path, run_id)
    try:
        before = ledger.totals(run_id=run_id)
        assert ledger.totals(run_id=run_id, stage=stage).media_calls < TAIL_JOBS
    finally:
        ledger.close()
    assert IMAGES <= before.media_calls < MEDIA_JOBS
    assert not (tmp_path / "runs" / "videos").exists()

    second = Cli(tmp_path, "resume", run_id)
    second.wait_for("The last step did not finish (the process stopped); continuing it.")
    out = second.finish()
    assert second.proc.returncode == EXIT_OK, out
    video = tmp_path / "runs" / "videos" / run_id / "pass-1" / f"{run_id}.mp4"
    assert f"Video: {video} (" in out
    ledger = run_ledger(tmp_path, run_id)
    try:
        assert_paid_once(ledger, run_id)
        events = read_events_jsonl(tmp_path / "runs" / "events" / f"{run_id}.jsonl")
        assert check_run(events, ledger.entries, Decimal("2.00")) == {
            "scored_before_accepted": [],
            "no_media_before_approval": [],
            "within_budget": [],
        }
    finally:
        ledger.close()
    reasons = [e.reason for e in events if isinstance(e, MediaJobStarted)]
    assert reasons.count("reclaimed") == 1  # the hung job, left running
    state = await read_state(run_id)
    assert state.finished
    assert state.assembly is not None
    assert state.assembly.path == str(video)
    assert (state.assembly.video_streams, state.assembly.audio_streams) == (1, 1)
