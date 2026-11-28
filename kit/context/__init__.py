"""Context engineering for the agent loop.

* :mod:`kit.context.tokens`: the :class:`TokenCounter` protocol, the character-based
  :class:`CharEstimate` and its correction from reported usage.
* :mod:`kit.context.policy`: :class:`ContextPolicy` (``Agent(context_policy=...)``):
  old tool-result clearing, then compaction into a summary, past a threshold of the
  model's input budget; :class:`ContextState` (the checkpointed edits) and the pure
  functions that derive the model view from it.

Artifacts by reference with expiry are in :mod:`kit.messages.refs` (the loop resolves
references with ``Agent(artifact_resolver=...)`` and shows a placeholder for expired
ones). The cache-stable prefix (frozen system prompt, tools in name order) is the loop's.
"""

from kit.context.policy import (
    COMPACTION_PURPOSE,
    DEFAULT_SUMMARY_SYSTEM,
    MAX_SUMMARY_FAILURES,
    MIN_RESULT_CHARS,
    RESULT_CHARS,
    SUMMARY_ID,
    ContextPolicy,
    ContextState,
    apply_context,
    clear_stub,
    clearable,
    compactable,
    render_transcript,
    summary_request_text,
)
from kit.context.tokens import (
    CharEstimate,
    TokenCounter,
    calibrated,
    observed_ratio,
)

__all__ = [
    "COMPACTION_PURPOSE",
    "DEFAULT_SUMMARY_SYSTEM",
    "MAX_SUMMARY_FAILURES",
    "MIN_RESULT_CHARS",
    "RESULT_CHARS",
    "SUMMARY_ID",
    "CharEstimate",
    "ContextPolicy",
    "ContextState",
    "TokenCounter",
    "apply_context",
    "calibrated",
    "clear_stub",
    "clearable",
    "compactable",
    "observed_ratio",
    "render_transcript",
    "summary_request_text",
]
