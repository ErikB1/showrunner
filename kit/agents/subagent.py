"""Agent-as-tool: another agent delegates a task to this one with a single tool call.

>>> researcher_tool = subagent(researcher, description="Research a topic; report facts.")
>>> director = Agent(name="director", model=..., tools=Toolset([researcher_tool]))

When to split work into several agents
--------------------------------------
Split when a sub-task needs a *different context* (a long tool-heavy search whose
transcript would crowd the parent's window), *different tools or permissions*, or a
*different model tier*; or when independent sub-tasks can run in parallel. Do not split
when the path is known (a workflow of plain graph nodes is cheaper and easier to test)
or when the parts need each other's full context (every hand-over loses detail).

Context isolation
-----------------
The child runs on its own thread with its own system prompt. Its input is the ``task``
string the parent model wrote (plus any typed arguments declared with ``args=``,
rendered as JSON after it): it never sees the parent's conversation, so the task
parameter's description tells the model to make the task self-contained.

Condensed return
----------------
The parent model receives one tool result: the child's final answer (its structured
output as JSON when the child has an ``output_schema``), or what ``summarize(result)``
returns. Never the child's transcript: that stays on the child's thread. The
application gets the whole outcome as the call's item, a :class:`SubagentReport`
(``thread_id``, stop, text, output, usage, turns and the child's own items), on
``AgentResult.items`` and the ``ToolCallFinished`` event.

What the parent model sees for each child stop
----------------------------------------------
Every child stop is an ordinary tool result the parent model can act on (retry with a
narrower task, continue without it, tell the user). One rule:

====================================  ====================================================
child stop                            parent tool result (text)
====================================  ====================================================
``completed``                         the condensed answer (see above)
any other stop: ``max_turns``,        ``The sub-agent 'x' did not finish (<reason>:
``budget_*``, ``loop_detected``,      <detail>).`` followed by ``Its last message: ...``
``max_tokens``, ``refusal``,          when the child wrote one (a refusal's text, a cut
``context_length``,                   answer, an invalid structured answer)
``invalid_output``, ``model_error``
error the loop treats as a bug        propagates out of the tool: the parent's executor
(``AdapterError``, ...)               reports ``internal_error`` (sanitised) or re-raises
                                      it (``on_internal_error="raise"`` / ``passthrough``)
paused (approval / question)          the parent pauses too (see below)
====================================  ====================================================

These results are not marked ``is_error`` (a tool cannot return an error *with* items);
the report item's ``stop`` tells the application what happened.

Policy derived from the child
-----------------------------
* ``side_effect``: the most dangerous class among the child's tools (``read`` if it
  has none). The parent's tool step then protects the delegation like any call of
  that class: a ``read`` delegate is simply re-run after a crash; a side-effecting one
  gets an in-flight marker and is never re-run (answered "may or may not have
  executed"), so a parent crash cannot repeat the child's spend.
* ``interrupts``: True when a child tool needs approval (and the child's executor has
  no callback approver) or may pause itself. Such a delegation never runs in parallel
  with other calls (resume values must pair with the right question); read-only,
  non-pausing delegates run in parallel like any read.
* ``needs_approval``: False. Approval happens inside the child, for the child's own
  calls, bound to their arguments; asking again for the delegation would be a second,
  less informative question. Tighten with ``tool.with_policy(needs_approval=True)``.
* ``timeout_s``: just above the child's own time budget, so the child normally stops
  itself (``budget_time``) before the executor's per-call timeout cancels it.

Budgets, ledger labels and events flow as for any agent run inside a tool
(``kit.runtime.context``): the child inherits the parent's ``run_id`` / ``stage`` /
labels, its tokens and dollars count against the parent's budget (its turns do not),
and its events are forwarded into the parent's event tree.

Limit, without a ledger: after a parent crash, the child's spend in the attempt that
died is not counted in the parent's budget. The tool reuses the finished child, or
continues it from its checkpoint, so only the spend after the restart is charged. It
cannot charge the reused part, because an earlier commit of the parent (at the child's
first pause) may already hold some of it, and the tool does not know how much. A root
agent with ``ledger=`` meters its whole subtree from the ledger and stays exact.

Pauses inside the child
-----------------------
:meth:`Agent.run` inside a tool uses a throwaway in-memory thread, so a child's pause
could never be answered. This tool instead runs the child on the **parent's
checkpointer**, on a thread derived from the parent's thread, the parent's tools span
(invocation + turn) and the call id, so every attempt of the call finds the same child
thread:

1. nothing there: start the child; paused: re-ask; finished: use that result (the call
   was re-run after the child had already finished); started but neither paused nor
   finished (a process died mid-run): continue it from its last checkpoint.
2. While the child is paused, the tool raises the parent's ``interrupt()`` with a
   :class:`SubagentPause` (the child's interrupt value plus its interrupt id) and, once
   answered, resumes the child with the answer.

**An answer names the pause it answers** (:class:`SubagentAnswer`: ``pause_id`` +
``value``; build it with :meth:`SubagentPause.answer` / :meth:`~SubagentPause.approve_all`).
LangGraph replays a node's earlier answers by position each time the node re-runs, so
when a child pauses twice within one parent step, the first answer comes back on the
second re-run although the child already consumed it. Binding each answer to the
child's pause id makes that safe: an answer whose pause is not the child's pending one
(already applied, or stale) is skipped, also after a crash between "child consumed the
answer" and "parent recorded its next pause". An answer that is not a
``SubagentAnswer``, or that the child rejects (e.g. an approval without the request's
``idempotency_key``; the child records nothing), is not applied: the tool asks again
with :attr:`SubagentPause.rejected` set to the reason. (Unlike a direct approval, the
resume call itself does not raise: the parent has already recorded the answer, and it
is skipped on every replay.)
"""

from __future__ import annotations

import inspect
import weakref
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, Literal

from langgraph.config import get_config
from langgraph.errors import is_invalid_resume
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_core import to_jsonable_python

from kit.agents.loop import Agent, AgentApp, AgentResult
from kit.llm.types import Usage, dumps_json
from kit.runtime.context import current_parent
from kit.runtime.events import StopInfo
from kit.tools import (
    APPROVAL_INTERRUPT_TYPE,
    ApprovalRequest,
    SideEffect,
    Tool,
    ToolCallContext,
    ToolOutput,
    ToolPolicy,
    tool,
)

__all__ = [
    "SUBAGENT_PAUSE_TYPE",
    "SubagentAnswer",
    "SubagentPause",
    "SubagentReport",
    "Summarizer",
    "may_pause",
    "subagent",
    "subagent_policy",
]

SUBAGENT_PAUSE_TYPE = "subagent_pause"

Summarizer = Callable[[AgentResult], str | Awaitable[str]]
"""Turns a completed child result into the text the parent model receives."""

TASK_DESCRIPTION = (
    "The task, self-contained: the sub-agent sees nothing of this conversation, only "
    "this text (and the other arguments)."
)

# LangGraph's configurable key for the running graph's checkpointer (as in kit.tools.step).
_CHECKPOINTER_KEY = "__pregel_checkpointer"
_SIDE_EFFECT_ORDER = list(SideEffect)  # declared from harmless to dangerous
_TIMEOUT_MARGIN_S = 5.0
_RESERVED = ("task", "call")


# =========================================================================== pauses


class SubagentAnswer(BaseModel):
    """The resume value for a :class:`SubagentPause`: the answer and the pause it is for."""

    model_config = ConfigDict(extra="forbid")

    pause_id: str
    value: Any


class SubagentPause(BaseModel):
    """The parent's interrupt value while a sub-agent waits for a human.

    ``value`` is the child's own interrupt value (an approval payload, a tool's question,
    or, for a sub-sub-agent, another ``SubagentPause``)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["subagent_pause"] = SUBAGENT_PAUSE_TYPE
    agent: str
    thread_id: str
    """The child's thread (its transcript and state)."""
    pause_id: str
    """The child's pending interrupt id; an answer must carry it."""
    value: Any
    rejected: str | None = None
    """Why the previous answer to this pause was rejected by the child, if it was."""

    def answer(self, value: Any) -> SubagentAnswer:
        """The resume value answering this pause with ``value``."""
        return SubagentAnswer(pause_id=self.pause_id, value=to_jsonable_python(value))

    def approve_all(self, reason: str | None = None) -> SubagentAnswer:
        """Approve every request of the child's approval pause (through nested pauses)."""
        return self._decide(approved=True, reason=reason)

    def deny_all(self, reason: str | None = None) -> SubagentAnswer:
        return self._decide(approved=False, reason=reason)

    def _decide(self, *, approved: bool, reason: str | None) -> SubagentAnswer:
        inner = self.value
        if isinstance(inner, dict) and inner.get("type") == SUBAGENT_PAUSE_TYPE:
            nested = SubagentPause.model_validate(inner)
            return self.answer(nested._decide(approved=approved, reason=reason))
        if isinstance(inner, dict) and inner.get("type") == APPROVAL_INTERRUPT_TYPE:
            requests = [ApprovalRequest.model_validate(r) for r in inner["requests"]]
            return self.answer(
                {r.call_id: r.approve(reason) if approved else r.deny(reason) for r in requests}
            )
        raise ValueError(
            f"sub-agent {self.agent!r} is not waiting for an approval; use .answer(value)"
        )


class SubagentReport(BaseModel):
    """The whole outcome of one delegation, for the application (the call's item)."""

    agent: str
    thread_id: str
    invocation_id: str
    stop: StopInfo | None
    text: str
    output: Any = None
    usage: Usage
    turns: int
    items: list[Any]

    @classmethod
    def of(cls, agent: str, result: AgentResult) -> SubagentReport:
        return cls(
            agent=agent,
            thread_id=result.thread_id,
            invocation_id=result.invocation_id,
            stop=result.stop,
            text=result.text,
            output=to_jsonable_python(result.output),
            usage=result.usage,
            turns=result.turns,
            items=result.items,
        )


# =========================================================================== policy


def may_pause(agent: Agent) -> bool:
    """Whether a run of ``agent`` can pause: a tool that needs approval (without a
    callback approver), or a tool that may ``interrupt()`` (incl. a pausing sub-agent)."""
    no_approver = agent.executor.approver is None
    return any(
        t.policy.interrupts or (no_approver and t.policy.requires_approval) for t in agent.tools
    )


def subagent_policy(agent: Agent, *, timeout_s: float | None = None) -> ToolPolicy:
    """The delegation's policy, derived from the child (see the module docstring)."""
    side = max(
        (t.policy.side_effect for t in agent.tools),
        key=_SIDE_EFFECT_ORDER.index,
        default=SideEffect.READ,
    )
    if timeout_s is None and agent.budget.max_seconds is not None:
        timeout_s = agent.budget.max_seconds + _TIMEOUT_MARGIN_S
    return ToolPolicy(
        side_effect=side, needs_approval=False, interrupts=may_pause(agent), timeout_s=timeout_s
    )


# =========================================================================== the tool


def subagent(
    agent: Agent,
    *,
    description: str,
    name: str | None = None,
    args: type[BaseModel] | None = None,
    summarize: Summarizer | None = None,
    timeout_s: float | None = None,
) -> Tool:
    """A tool that runs ``agent`` on a task and returns its condensed answer.

    ``description`` is what the parent model reads to decide when to delegate. The tool's
    parameters are ``task`` (a string) plus the fields of ``args``, if given (a Pydantic
    model: they become typed tool parameters and reach the child as JSON after the
    task). ``summarize`` replaces the default condensed answer of a completed child.
    ``timeout_s`` overrides the per-call timeout (default: see the module docstring).
    """
    fields = dict(args.model_fields) if args is not None else {}
    clash = sorted(set(fields) & set(_RESERVED))
    if clash:
        raise ValueError(f"args fields {clash} clash with the subagent tool's own parameters")
    delegate = _Delegate(agent, summarize)

    async def delegate_task(**kwargs: Any) -> ToolOutput:
        call: ToolCallContext = kwargs.pop("call")
        task: str = kwargs.pop("task")
        inputs = args.model_validate(kwargs) if args is not None else None
        return await delegate(_render_task(task, inputs), call.call_id)

    # The model-facing schema comes from this signature: ``task``, the fields of
    # ``args`` (their FieldInfo carries default, constraints and description) and the
    # injected call context (not in the schema).
    kw = inspect.Parameter.KEYWORD_ONLY
    params = [
        inspect.Parameter(
            "task", kw, annotation=Annotated[str, Field(description=TASK_DESCRIPTION)]
        ),
        *(inspect.Parameter(n, kw, annotation=f.annotation, default=f) for n, f in fields.items()),
        inspect.Parameter("call", kw, annotation=ToolCallContext),
    ]
    delegate_task.__signature__ = inspect.Signature(params)
    delegate_task.__annotations__ = {p.name: p.annotation for p in params}
    make = tool(
        name=name or agent.name,
        description=description,
        policy=subagent_policy(agent, timeout_s=timeout_s),
    )
    return make(delegate_task)


def _render_task(task: str, inputs: BaseModel | None) -> str:
    if inputs is None:
        return task
    return f"{task}\n\nInputs (JSON):\n{dumps_json(inputs.model_dump(mode='json'))}"


class _Delegate:
    """Runs (or continues) the child for one call and condenses its result."""

    def __init__(self, agent: Agent, summarize: Summarizer | None) -> None:
        self.agent = agent
        self.summarize = summarize
        # One compiled child per checkpointer: its StepRuntime (in-flight marker tokens)
        # must outlive a single tool attempt.
        self._apps: weakref.WeakKeyDictionary[Any, AgentApp] = weakref.WeakKeyDictionary()

    async def __call__(self, task: str, call_id: str) -> ToolOutput:
        result = await self._run(task, call_id)
        return await self._condense(result)

    def _app(self, checkpointer: Any) -> AgentApp:
        app = self._apps.get(checkpointer)
        if app is None:
            app = self._apps[checkpointer] = self.agent.compile(checkpointer)
        return app

    async def _run(self, task: str, call_id: str) -> AgentResult:
        try:
            conf = get_config().get("configurable", {})
        except RuntimeError as exc:
            raise RuntimeError(
                "a subagent tool runs inside an agent's tool batch (a LangGraph node)"
            ) from exc
        checkpointer = conf.get(_CHECKPOINTER_KEY)
        if checkpointer is None:
            raise RuntimeError("a subagent tool needs a graph with a checkpointer")
        app = self._app(checkpointer)
        link = current_parent()
        parts = (conf.get("thread_id"), link.span_id if link is not None else None, call_id)
        thread = "/".join(str(p) for p in parts if p)
        config: Any = {"configurable": {"thread_id": thread}}

        snapshot = await app.graph.aget_state(config)
        if snapshot.interrupts or (snapshot.values and not snapshot.next):
            result = await app.result(thread)  # paused, or finished by an earlier attempt
        elif snapshot.values:
            result = await app.resume(thread)  # an earlier attempt died mid-run
        else:
            result = await app.run(task, thread_id=thread)

        rejected: str | None = None
        while result.interrupted:
            (pending,) = (await app.graph.aget_state(config)).interrupts
            asked = SubagentPause(
                agent=self.agent.name,
                thread_id=thread,
                pause_id=pending.id,
                value=pending.value,
                rejected=rejected,
            )
            # Validated here, not with interrupt(response_schema=...): a ValidationError
            # raised inside a tool would end the call as an internal error. The answer is
            # recorded either way; an unusable one is skipped on every replay.
            raw = interrupt(asked.model_dump(mode="json"))
            try:
                answer = SubagentAnswer.model_validate(raw)
            except ValidationError as exc:
                rejected = (
                    "not a SubagentAnswer; answer with SubagentPause.approve_all() or "
                    f".answer(value) (AgentResult.approve_all() does not see it): {exc}"
                )
                continue
            if answer.pause_id != pending.id:
                continue  # answers an earlier pause (already applied) or is stale
            try:
                result = await app.resume(thread, answer.value)
            except Exception as exc:
                if not is_invalid_resume(exc):
                    raise
                rejected = str(exc)  # the child recorded nothing: ask again
            else:
                rejected = None
        return result

    async def _condense(self, result: AgentResult) -> ToolOutput:
        report = SubagentReport.of(self.agent.name, result)
        if result.completed:
            if self.summarize is not None:
                summary = self.summarize(result)
                text = await summary if inspect.isawaitable(summary) else summary
            elif result.output is not None:
                text = dumps_json(to_jsonable_python(result.output))
            else:
                text = result.text
        else:
            text = _unfinished(self.agent.name, result)
        return ToolOutput(text, items=[report.model_dump(mode="json")])


def _unfinished(name: str, result: AgentResult) -> str:
    stop = result.stop or StopInfo(reason="unknown")
    reason = f"{stop.reason}: {stop.detail}" if stop.detail else stop.reason
    text = f"The sub-agent {name!r} did not finish ({reason})."
    if result.text:
        text += f" Its last message: {result.text}"
    return text
