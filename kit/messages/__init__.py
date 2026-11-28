"""Conversation views (stored / model / API) and dangling-tool-call repair.

* :mod:`kit.messages.views`: :class:`StoredMessage` (persisted), the model view
  (canonical :class:`~kit.llm.types.Message` s for a ``Request``) and
  :class:`ApiMessage` (UI / SSE / external clients), with pure conversions.
* :mod:`kit.messages.refs`: the minimal artifact-reference contract the views need.
* :mod:`kit.messages.repair`: :func:`repair_tool_calls` makes a damaged history
  valid again (unanswered, partial, misplaced, orphan and duplicate tool results),
  never discarding a real result or claiming a tool did not run when it may have.
"""

from kit.messages.refs import ArtifactOffloader, ArtifactRef, ArtifactResolver, require_aware
from kit.messages.repair import (
    NO_RESULT_READ_TEXT,
    NO_RESULT_SIDE_EFFECT_TEXT,
    NO_RESULT_TEXT,
    TRUNCATED_ARGS_TEXT,
    RepairAction,
    RepairResult,
    SideEffectLookup,
    repair_tool_calls,
)
from kit.messages.views import (
    ApiBlock,
    ApiImage,
    ApiMessage,
    ApiReasoning,
    ApiText,
    ApiToolCall,
    ApiToolResult,
    ArtifactRefBlock,
    StoredBlock,
    StoredMessage,
    StoredToolResult,
    artifact_placeholder,
    collect_artifact_refs,
    to_api,
    to_model,
    to_model_message,
    to_stored,
)

__all__ = [
    "NO_RESULT_READ_TEXT",
    "NO_RESULT_SIDE_EFFECT_TEXT",
    "NO_RESULT_TEXT",
    "TRUNCATED_ARGS_TEXT",
    "ApiBlock",
    "ApiImage",
    "ApiMessage",
    "ApiReasoning",
    "ApiText",
    "ApiToolCall",
    "ApiToolResult",
    "ArtifactOffloader",
    "ArtifactRef",
    "ArtifactRefBlock",
    "ArtifactResolver",
    "RepairAction",
    "RepairResult",
    "SideEffectLookup",
    "StoredBlock",
    "StoredMessage",
    "StoredToolResult",
    "artifact_placeholder",
    "collect_artifact_refs",
    "repair_tool_calls",
    "require_aware",
    "to_api",
    "to_model",
    "to_model_message",
    "to_stored",
]
