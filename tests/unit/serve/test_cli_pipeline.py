"""The pipeline commands' offline parts: pause dispatch, the question and approval
handlers, the offline test model, the ``trace`` command and the checks made before a run
starts. ``run`` / ``resume``
end to end (they need the Postgres checkpointer) are in
``tests/postgres/test_pipeline_cli.py``."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import click
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from typer.testing import CliRunner

from evals.trajectory import check_run
from kit.artifacts import FilesystemArtifactStore
from kit.llm.ledger import Ledger
from kit.llm.types import Message, Request, Role, TextBlock, ToolCallBlock, ToolResultBlock
from kit.runtime import AGENT_LEDGER_LABELS, MemoryEventSink, tracer_provider
from kit.testing import ScriptedToolCall
from serve import cli
from serve.cli import (
    PAUSE_HANDLERS,
    UnsupportedPauseError,
    app,
    format_script,
    format_storyboard,
    handle_pause,
)
from serve.contact_sheet import write_contact_sheet
from serve.offline import (
    QUESTIONS,
    offline_images,
    offline_model,
    offline_price_table,
    offline_responder,
    offline_scorer,
    parse_answer,
)
from serve.runs import OFFLINE_KEYFRAMES
from studio.graph import KeyframesSetup, Pause, Pipeline, hold_run
from studio.media import JobRunner, MemoryJobStore
from studio.schemas import Script, Storyboard
from studio.stages.interview import QUESTION_INTERRUPT_TYPE
from studio.stages.script import APPROVAL_INTERRUPT_TYPE
from studio.stages.storyboard import APPROVAL_INTERRUPT_TYPE as STORYBOARD_APPROVAL
from tests.unit.studio.stage_fakes import retriever

QUESTION = {
    "type": QUESTION_INTERRUPT_TYPE,
    "field": "duration_s",
    "question": "How long should it be?",
    "reason": "duration (seconds): must be at most 60 (got 180)",
    "number": 3,
    "max_questions": 10,
    "missing": [{"field": "duration_s", "kind": "invalid", "message": "too long"}],
}


SCRIPT = {
    "title": "Pip in the snow",
    "scenes": [
        {"duration_s": 12, "visuals": "A fox in a snowy forest.", "narration": "Pip wakes.",
         "citations": [1]},
        {"duration_s": 18, "visuals": "Pip runs home.", "narration": "", "citations": []},
    ],
}  # fmt: skip
SOURCE = {
    "number": 1,
    "chunk_id": "notes#0",
    "source_id": "notes",
    "title": "Short-form structure",
    "author": "Studio notes",
    "url": None,
    "user_supplied": False,
    "location": "Structure, paragraph 1",
    "char_start": 0,
    "char_end": 10,
    "text": "Open on an image.",
    "query": "q",
    "rerank_score": None,
}


def approval(revisions_left: int = 2, problems: list[str] | None = None) -> Pause:
    value = {
        "type": APPROVAL_INTERRUPT_TYPE,
        "run_id": "run-1",
        "version": 3 - revisions_left,
        "revisions_left": revisions_left,
        "decisions": ["approve", "revise"] if revisions_left else ["approve"],
        "script": SCRIPT,
        "total_duration_s": 30,
        "target_duration_s": 30,
        "sources": [SOURCE],
        "refine_outcome": "max_rounds" if problems else "accepted",
        "open_problems": problems or [],
    }
    return Pause(APPROVAL_INTERRUPT_TYPE, "i-9", value)


def _shot(scene: int, k: int, seconds: int, narration: str) -> dict[str, object]:
    return {
        "id": f"sc{scene:02d}-sh{k:02d}",
        "scene": scene,
        "duration_s": seconds,
        "framing": "wide shot" if k == 1 else "close-up",
        "characters": ["Pip"],
        "setting": "a snowy forest at dawn",
        "action": "Pip wakes under a pine.",
        "image_prompt": "Pip curled under a snowy pine, wide shot, dawn light",
        "narration": narration,
    }


STORYBOARD = {
    "bible": {
        "style": "Watercolour, soft winter light.",
        "characters": [{"name": "Pip", "role": "the hero", "look": "a small red fox"}],
    },
    "shot_list": {
        "shots": [
            _shot(1, 1, 6, "Pip"),
            _shot(1, 2, 6, "wakes."),
            _shot(2, 1, 9, ""),
            _shot(2, 2, 9, ""),
        ]
    },
}


def storyboard_approval(problems: list[str] | None = None) -> Pause:
    value = {
        "type": STORYBOARD_APPROVAL,
        "run_id": "run-1",
        "version": 1,
        "revisions_left": 2,
        "decisions": ["approve", "revise"],
        "storyboard": STORYBOARD,
        "scenes": SCRIPT["scenes"],
        "total_duration_s": 30,
        "script_duration_s": 30,
        "continuity_passed": not problems,
        "rounds": 3 if problems else 1,
        "open_problems": problems or [],
    }
    return Pause(STORYBOARD_APPROVAL, "i-10", value)


def lines(*answers: str | None) -> Iterator[str | None]:
    return iter(answers)


def test_an_interview_question_is_shown_and_answered() -> None:
    shown: list[str] = []
    answers = lines("", "   ", " 45 seconds ")
    value = handle_pause(
        Pause(QUESTION_INTERRUPT_TYPE, "i-1", QUESTION), shown.append, lambda: next(answers)
    )
    assert value == "45 seconds"
    assert "Question 3/10 (duration_s): How long should it be?" in shown
    assert any("asked again: duration (seconds): must be at most 60" in s for s in shown)
    assert shown.count("  (an answer is needed)") == 2


def test_end_of_input_at_a_question_gives_no_answer() -> None:
    answers = lines(None)
    assert (
        handle_pause(
            Pause(QUESTION_INTERRUPT_TYPE, "i-1", QUESTION), lambda _: None, lambda: next(answers)
        )
        is None
    )


def test_an_unknown_pause_type_is_an_error_not_a_guess() -> None:
    pause = Pause("tool_approval", "i-2", {"type": "tool_approval"})
    with pytest.raises(
        UnsupportedPauseError, match=r"'tool_approval'.*supported: interview_question"
    ):
        handle_pause(pause, lambda _: None, lambda: "yes")
    assert set(PAUSE_HANDLERS) == {
        QUESTION_INTERRUPT_TYPE,
        APPROVAL_INTERRUPT_TYPE,
        STORYBOARD_APPROVAL,
    }


def test_the_script_is_shown_for_approval_and_approved() -> None:
    shown: list[str] = []
    answers = lines("maybe", "approve")
    value = handle_pause(approval(), shown.append, lambda: next(answers))
    assert value == {"decision": "approve"}
    text = "\n".join(shown)
    assert "Script for approval: version 1 (writer/critic: accepted; revisions left: 2)" in text
    assert "\n".join(format_script(Script.model_validate(SCRIPT))) in text
    assert "  Scene 1 (12 s; cites [1])" in text
    assert "    Narration: (none)" in text
    assert "Total: 30 s (target 30 s)" in text
    assert "  [1] Short-form structure (Studio notes; Structure, paragraph 1)" in text
    assert '  (type "approve", or "revise: <what to change>")' in shown


def test_a_revision_needs_notes_and_is_refused_at_the_cap() -> None:
    answers = lines("revise", "  ", "make the ending happier")
    shown: list[str] = []
    value = handle_pause(approval(), shown.append, lambda: next(answers))
    assert value == {"decision": "revise", "notes": "make the ending happier"}
    assert shown.count("  What should change?") == 2
    answers = lines("Revise: brighter colours")
    value = handle_pause(approval(), lambda _: None, lambda: next(answers))
    assert value == {"decision": "revise", "notes": "brighter colours"}

    capped: list[str] = []
    answers = lines("revise: again", "approve")
    value = handle_pause(approval(revisions_left=0), capped.append, lambda: next(answers))
    assert value == {"decision": "approve"}
    assert 'No revisions left: type "approve".' in capped
    assert '  (no revisions left: type "approve")' in capped


def test_open_problems_are_shown_and_end_of_input_gives_no_answer() -> None:
    shown: list[str] = []
    answers = lines("revise", None)
    pause = approval(problems=["story: the ending is abrupt"])
    assert handle_pause(pause, shown.append, lambda: next(answers)) is None
    assert "  - story: the ending is abrupt" in shown


def test_the_storyboard_is_shown_for_approval_and_revised() -> None:
    shown: list[str] = []
    answers = lines("revise: a red scarf for Pip")
    value = handle_pause(storyboard_approval(), shown.append, lambda: next(answers))
    assert value == {"decision": "revise", "notes": "a red scarf for Pip"}
    text = "\n".join(shown)
    assert (
        "Storyboard for approval: version 1 (continuity check passed after 1 round(s); "
        "revisions left: 2)"
    ) in text
    board = Storyboard.model_validate(STORYBOARD)
    scenes = Script.model_validate(SCRIPT).scenes
    assert "\n".join(format_storyboard(board, scenes)) in text
    assert "Style: Watercolour, soft winter light." in text
    assert "  Pip (the hero): a small red fox" in text
    assert "  Scene 2 (18 s): Pip runs home." in text
    assert "    sc01-sh02 (6 s) close-up; on screen: Pip" in text
    assert "      Narration:    (none)" in text
    assert "Total: 4 shots, 30 s (script 30 s)" in text

    problems: list[str] = []
    answers = lines("approve")
    pause = storyboard_approval(["scene 2: a jump cut"])
    assert handle_pause(pause, problems.append, lambda: next(answers)) == {"decision": "approve"}
    assert any("continuity check NOT passed after 3 round(s)" in line for line in problems)
    assert "  - scene 2: a jump cut" in problems


def test_a_run_that_ended_before_the_storyboard_stage_prints_its_result() -> None:
    """A run finished at the script approval by an earlier version of the pipeline."""
    from studio.graph import RunState
    from tests.unit.studio.stage_fakes import interview_result
    from tests.unit.studio.test_storyboard import script_result

    shown: list[str] = []
    state = RunState(
        run_id="run-old",
        values={"interview_result": interview_result(), "script_result": script_result()},
        pause=None,
        finished=True,
    )
    code = cli._print_result(shown.append, state, cli._Shown(shown.append))
    assert code == cli.EXIT_OK
    assert "Approved script (version 1, after 0 revision(s)):" in shown
    assert "No storyboard: this run finished before the pipeline had a storyboard stage." in shown


def test_offline_answer_parsing() -> None:
    assert parse_answer("duration_s", "about 45 seconds") == 45
    assert parse_answer("duration_s", "short") is None
    assert parse_answer("style_references", "Ghibli, paper cut-out; noir") == [
        "Ghibli",
        "paper cut-out",
        "noir",
    ]
    assert parse_answer("must_avoid", "None.") == []
    assert parse_answer("characters", "Pip: a red fox; Owl") == [
        {"name": "Pip", "description": "a red fox"},
        {"name": "Owl", "description": "Owl"},
    ]
    assert parse_answer("tone", " cosy ") == "cosy"


async def test_the_offline_model_runs_the_whole_pipeline_deterministically(
    tmp_path: Path,
) -> None:
    answers = {
        "audience": "kids",
        "tone": "cosy",
        "style_references": "Ghibli",
        "duration_s": "30 s",
        "aspect_ratio": "9:16",
        "characters": "none",
        "must_have": "snow",
        "must_avoid": "none",
    }
    results = []
    for i in range(2):  # the same answers give the same brief in any process
        saver = InMemorySaver()
        ledger = Ledger(table=offline_price_table(), index_labels=AGENT_LEDGER_LABELS)
        store = FilesystemArtifactStore(tmp_path / str(i))
        events = MemoryEventSink()
        pipeline = Pipeline(
            offline_model(),
            ledger=ledger,
            tracer=tracer_provider(exporter=InMemorySpanExporter()),
            checkpointer=saver,
            retriever=retriever(),
            keyframes=KeyframesSetup(
                images=offline_images(),
                scorer=offline_scorer(store),
                runner=JobRunner(MemoryJobStore(), store, ledger),
                config=OFFLINE_KEYFRAMES,
            ),
            event_sinks=[events],
        )
        async with hold_run(saver, "r") as lease:
            run = pipeline.run(lease)
            state = await run.start("A fox in the snow.", research_mode="fixed")  # call counts
            while not state.finished:
                assert state.pause is not None
                if state.pause.type in (APPROVAL_INTERRUPT_TYPE, STORYBOARD_APPROVAL):
                    state = await run.answer(state.pause, {"decision": "approve"})
                    continue
                field = state.pause.value["field"]
                assert state.pause.value["question"] == QUESTIONS[field]
                state = await run.answer(state.pause, answers[field])
        assert state.interview is not None
        assert state.script is not None
        assert state.storyboard is not None
        keyframes = state.keyframes
        assert keyframes is not None
        results.append(
            (
                state.interview.brief,
                state.script.script,
                state.storyboard.storyboard,
                [(s.id, s.status, s.accepted) for s in keyframes.shots],
            )
        )
        scenes = len(state.script.script.scenes)
        shots = len(state.storyboard.storyboard.shots)
        # the offline alignment fails each scene's "medium shot": revised once, then passes
        assert [s.status for s in keyframes.shots] == ["passed"] * shots
        retried = [s.id for s in keyframes.shots if s.accepted_attempt == 2]
        assert len(retried) == keyframes.revision_calls == scenes
        images = 2 * shots + 2 * len(retried)  # no characters: 2 style references
        assert keyframes.generated == images + 2
        # interview, plot, script; bible + one shot writer per scene; keyframes
        llm = 17 + 1 + 2 + 1 + scenes + keyframes.revision_calls
        assert ledger.totals(run_id="r").calls == llm + images + 2
        assert ledger.totals(run_id="r", stage="keyframes").media_calls == images + 2
        assert ledger.cost(run_id="r") > 0  # the fictional test price
        assert check_run(events.events, ledger.entries, None) == {
            "scored_before_accepted": [],
            "no_media_before_approval": [],
            "within_budget": [],
        }
        sheet = await write_contact_sheet(keyframes, store, tmp_path / f"sheet{i}", title="t")
        page = sheet.read_text()
        assert all(s.id in page for s in keyframes.shots)
        assert len(list((sheet.parent / "img").iterdir())) == images + 2
        lines = cli.format_keyframes(keyframes)
        assert lines[0].startswith(f"Keyframes (pass 1): {shots} shot(s): {shots} passed")
    assert results[0] == results[1]
    brief, script, storyboard, _ = results[0]
    assert brief is not None
    assert brief.aspect_ratio == "9:16"
    assert script.total_duration_s == brief.duration_s
    assert "snow" in script.scenes[0].visuals
    assert storyboard.shot_list.total_duration_s == script.total_duration_s
    assert {s.scene for s in storyboard.shots} == set(range(1, len(script.scenes) + 1))


@pytest.fixture(autouse=True)
def _no_database(monkeypatch: pytest.MonkeyPatch) -> None:
    """The commands must not look anything up in a database the developer has set."""
    monkeypatch.delenv("SHOWRUNNER_DATABASE_URL", raising=False)


async def test_trace_prints_the_runs_tree_from_the_local_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    tracer = tracer_provider(path=tmp_path / "runs" / "traces.jsonl")
    saver = InMemorySaver()
    ledger = Ledger(table=offline_price_table(), index_labels=AGENT_LEDGER_LABELS)
    pipeline = Pipeline(
        offline_model(), ledger=ledger, tracer=tracer, checkpointer=saver, retriever=retriever()
    )
    async with hold_run(saver, "run-t") as lease:
        state = await pipeline.run(lease).start("A fox.")
        assert state.pause is not None
    tracer.shutdown()

    out = CliRunner().invoke(app, ["trace", "run-t"])
    assert out.exit_code == 0, out.output
    text = out.output.splitlines()
    assert text[0].startswith("trace 0x")
    assert "run run-t" in text[0]
    assert sum("chat offline-interview" in line for line in text) == 2

    missing = CliRunner().invoke(app, ["trace", "run-other"])
    assert missing.exit_code == 2
    assert "no spans of run 'run-other'" in missing.output


def test_trace_without_a_trace_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    out = CliRunner().invoke(app, ["trace", "run-x"])
    assert out.exit_code == 2
    assert "no trace file at runs/traces.jsonl" in out.output


def test_run_needs_a_provider_and_resume_a_run_id() -> None:
    assert CliRunner().invoke(app, ["run", "a fox"]).exit_code == 2
    assert CliRunner().invoke(app, ["resume"]).exit_code == 2
    assert CliRunner().invoke(app, ["run", "a fox", "--provider", "nope"]).exit_code == 2


def test_run_without_a_database_url_is_a_configuration_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    out = CliRunner().invoke(app, ["run", "a fox", "--provider", "offline"])
    assert out.exit_code == 2
    assert "Run id: run-" in out.output
    assert "cannot open the checkpoint database" in out.output
    assert "docker compose up -d db" in out.output


def test_a_real_provider_without_the_ml_extra_fails_before_the_run_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "_has_ml", lambda: False)
    out = CliRunner().invoke(app, ["run", "a fox", "--provider", "ollama"])
    assert out.exit_code == 2
    assert out.output.splitlines() == [f"error: {cli.ML_HINT}"]  # one line, no run id
    assert "uv sync --extra ml" in out.output


def test_a_real_provider_without_the_media_extra_fails_before_the_run_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "_has_ml", lambda: True)
    monkeypatch.setattr(cli, "_has_media", lambda: False)
    out = CliRunner().invoke(app, ["run", "a fox", "--provider", "ollama"])
    assert out.exit_code == 2
    assert out.output.splitlines() == [f"error: {cli.MEDIA_HINT}"]
    assert "uv sync --extra media" in out.output


def test_a_bad_dollar_ceiling_is_refused() -> None:
    out = CliRunner().invoke(app, ["run", "a fox", "-p", "offline", "--max-dollars", "lots"])
    assert out.exit_code == 2
    assert "--max-dollars must be a non-negative number" in out.output


def test_keyframes_without_a_database_url_is_a_configuration_error() -> None:
    out = CliRunner().invoke(app, ["keyframes", "run-x"])
    assert out.exit_code == 2
    assert "cannot open the checkpoint database" in out.output


def test_a_bad_reference_file_fails_before_the_run_starts(tmp_path: Path) -> None:
    pdf = tmp_path / "notes.pdf"
    pdf.write_text("x")
    for path in (tmp_path / "missing.md", pdf):
        out = CliRunner().invoke(
            app, ["run", "a fox", "--provider", "offline", "--reference", str(path)]
        )
        assert out.exit_code == 2
        assert "cannot read a reference file" in out.output
        assert "Run id" not in out.output
    twin = tmp_path / "sub"
    twin.mkdir()
    (tmp_path / "a.md").write_text("# A")
    (twin / "a.md").write_text("# B")
    out = CliRunner().invoke(
        app,
        ["run", "a fox", "-p", "offline", "--reference", str(tmp_path / "a.md"),
         "--reference", str(twin / "a.md")],
    )  # fmt: skip
    assert out.exit_code == 2
    assert "same name" in out.output


# --------------------------------------------------------------------------- research agent


async def test_the_offline_rule_searches_the_request_keeps_two_then_answers() -> None:
    from studio.stages.research import ResearchStage
    from tests.unit.studio.stage_fakes import BRIEF

    model = offline_model()
    result = await ResearchStage(retriever(), model).research(BRIEF, mode="agent")
    agent = result.agent
    assert agent is not None
    assert agent.stop_reason == "completed"
    assert [(s.query, s.scope) for s in agent.searches] == [(BRIEF.request, "library")]
    assert [k.number for k in agent.kept] == [1, 2]
    assert agent.final_text == "Done."
    assert agent.turns == 3
    assert len(result.passages) == 2  # two library passages kept: no top-up


def test_the_offline_rule_is_decided_from_message_roles() -> None:
    respond = offline_responder()
    md = {"prompt": "research/agent"}
    task = Message(role=Role.USER, content=[TextBlock(text="Brief:\nRequest: a fox\nTone: x")])

    def call(name: str, i: str) -> Message:
        return Message(role=Role.ASSISTANT, content=[ToolCallBlock(id=i, name=name, arguments={})])

    def result(i: str, text: str) -> Message:
        block = ToolResultBlock(tool_call_id=i, content=[TextBlock(text=text)])
        return Message(role=Role.TOOL, content=[block])

    def calls(messages: list[Message]) -> list[tuple[str, dict[str, Any]]]:
        blocks = respond(Request(messages=messages, metadata=md)).blocks
        return [(b.name, b.arguments) for b in blocks if isinstance(b, ScriptedToolCall)]

    def text(messages: list[Message]) -> list[str]:
        blocks = respond(Request(messages=messages, metadata=md)).blocks
        return [b.text for b in blocks if isinstance(b, TextBlock)]

    found = '<passage id="p1" title="a">x</passage><passage id="p2" title="b">y</passage>'
    searched = [task, call("search", "c1"), result("c1", found)]
    kept = [*searched, call("keep", "c2"), result("c2", "ok")]
    assert calls([task]) == [("search", {"query": "a fox", "scope": "library"})]
    reason = "offline test model"
    assert calls(searched) == [
        ("keep", {"passage_id": "p1", "reason": reason}),
        ("keep", {"passage_id": "p2", "reason": reason}),
    ]
    assert text(kept) == ["Done."]
    assert calls(kept) == []
    # a later search result after a keep: still done
    assert text([*kept, call("search", "c3"), result("c3", found)]) == ["Done."]


def test_the_research_option() -> None:
    out = CliRunner().invoke(app, ["run", "a fox", "-p", "offline", "--research", "magic"])
    assert out.exit_code == 2
    out = CliRunner().invoke(app, ["run", "a fox", "-p", "offline", "--research", "agent"])
    assert out.exit_code == 2  # accepted; then no database here
    assert "cannot open the checkpoint database" in out.output


def test_agent_mode_needs_a_model_with_tool_calling() -> None:
    from kit.testing import SCRIPTED_CAPABILITIES, ScriptedModel
    from serve.runs import RunSetupError, check_research_model

    plain = ScriptedModel(
        [], capabilities=SCRIPTED_CAPABILITIES.model_copy(update={"tool_calling": False})
    )
    check_research_model(plain, "fixed")
    check_research_model(offline_model(), "agent")
    with pytest.raises(RunSetupError, match="tool calling"):
        check_research_model(plain, "agent")


def test_the_research_agent_line() -> None:
    from kit.llm.types import Usage
    from studio.stages.research import AgentKept, AgentResearch, AgentSearch

    agent = AgentResearch(
        stop_reason="completed",
        turns=3,
        searches=[AgentSearch(query="q", scope="library", turn=1)],
        kept=[AgentKept(number=1, reason="r", first_search=0, scope="library")],
        topped_up=2,
        reference_added_by_code=True,
        final_text="Done.",
        usage=Usage(),
        model_calls=3,
    )
    assert cli.format_research_agent(agent) == (
        "Research agent: 1 search, 1 passage(s) kept, 3 added by code (stopped: completed)"
    )


def test_the_research_agent_is_the_default_of_run() -> None:
    import typer.main

    command = typer.main.get_command(app)
    run_command = command.commands["run"]  # type: ignore[attr-defined]
    [option] = [p for p in run_command.params if p.name == "research"]
    assert str(option.default) == "agent"
    assert cli.RunOptions().research_mode == "agent"
    result = CliRunner().invoke(app, ["run", "--help"])
    assert result.exit_code == 0, result.output
    assert "--research" in click.unstyle(result.output)  # GitHub Actions forces Rich's styles
