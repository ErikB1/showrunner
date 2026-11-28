"""Tools: ``@tool`` decorator, schema generation, toolsets, policy and the executor.

Typical use::

    from kit.tools import Toolset, ToolExecutor, tool

    @tool
    async def search(query: str, limit: int = 5) -> str:
        '''Search the reference corpus.'''
        ...

    toolset = Toolset([search, ...])
    request = Request(messages=history, tools=toolset.specs())
    response = await model.complete(request)
    batch = await ToolExecutor(toolset).execute(response.message)
    history += [response.message, batch.message]   # batch.message is None if no calls

Modules: :mod:`~kit.tools.tool` (decorator, dependency injection),
:mod:`~kit.tools.schema` (schema shaping, name rules), :mod:`~kit.tools.result`
(``(content, items)``, ``ToolError``), :mod:`~kit.tools.policy` (side-effect
classes, idempotency keys), :mod:`~kit.tools.toolset` (ordering, narrowing),
:mod:`~kit.tools.executor` (validation, approval, parallelism, error handling),
:mod:`~kit.tools.outcomes` (``ToolOutcome`` and the canonical texts for calls that
were lost, not executed or skipped),
:mod:`~kit.tools.step` (``run_tool_step``: the tools node of a LangGraph loop, with
approval and tool interrupts and resume; read it for the required graph routing).
"""

from kit.tools.executor import (
    ApprovalDecision,
    ApprovalDecisionError,
    ApprovalRequest,
    Approver,
    BatchProgress,
    CallStartHook,
    CompletedCall,
    DecisionLike,
    ToolBatch,
    ToolCallStart,
    ToolExecution,
    ToolExecutor,
    ToolObserver,
    UndeclaredInterruptError,
)
from kit.tools.outcomes import (
    NOT_EXECUTED_TEXT,
    SKIPPED_TEXT,
    ToolOutcome,
    error_result,
    lost_text,
    not_executed_text,
    skipped_text,
    stop_on_failure_blocker,
)
from kit.tools.policy import SideEffect, ToolPolicy, idempotency_key
from kit.tools.result import NO_OUTPUT_TEXT, ToolError, ToolOutput, coerce_output
from kit.tools.schema import (
    PARAM_NAME_PATTERN,
    TOOL_NAME_PATTERN,
    ArgumentValidator,
    ToolDefinitionError,
    parse_docstring,
    tool_parameters_schema,
)
from kit.tools.step import (
    APPROVAL_INTERRUPT_TYPE,
    DEFAULT_STEP_RUNTIME,
    ApprovalAnswer,
    ApprovalAnswerItem,
    InFlight,
    StepObserver,
    StepRuntime,
    ToolStep,
    ToolStepDurabilityError,
    ToolStepResult,
    ToolStepState,
    UnboundApprovalAnswer,
    add_tool_step_node,
    run_tool_step,
)
from kit.tools.tool import (
    Deps,
    Inject,
    MissingDependency,
    Tool,
    ToolArgumentError,
    ToolCallContext,
    canonicalize,
    to_json_data,
    tool,
)
from kit.tools.toolset import Toolset

__all__ = [
    "APPROVAL_INTERRUPT_TYPE",
    "DEFAULT_STEP_RUNTIME",
    "NOT_EXECUTED_TEXT",
    "NO_OUTPUT_TEXT",
    "PARAM_NAME_PATTERN",
    "SKIPPED_TEXT",
    "TOOL_NAME_PATTERN",
    "ApprovalAnswer",
    "ApprovalAnswerItem",
    "ApprovalDecision",
    "ApprovalDecisionError",
    "ApprovalRequest",
    "Approver",
    "ArgumentValidator",
    "BatchProgress",
    "CallStartHook",
    "CompletedCall",
    "DecisionLike",
    "Deps",
    "InFlight",
    "Inject",
    "MissingDependency",
    "SideEffect",
    "StepObserver",
    "StepRuntime",
    "Tool",
    "ToolArgumentError",
    "ToolBatch",
    "ToolCallContext",
    "ToolCallStart",
    "ToolDefinitionError",
    "ToolError",
    "ToolExecution",
    "ToolExecutor",
    "ToolObserver",
    "ToolOutcome",
    "ToolOutput",
    "ToolPolicy",
    "ToolStep",
    "ToolStepDurabilityError",
    "ToolStepResult",
    "ToolStepState",
    "Toolset",
    "UnboundApprovalAnswer",
    "UndeclaredInterruptError",
    "add_tool_step_node",
    "canonicalize",
    "coerce_output",
    "error_result",
    "idempotency_key",
    "lost_text",
    "not_executed_text",
    "parse_docstring",
    "run_tool_step",
    "skipped_text",
    "stop_on_failure_blocker",
    "to_json_data",
    "tool",
    "tool_parameters_schema",
]
