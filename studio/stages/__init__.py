"""Pipeline stages: each a LangGraph graph with model calls inside (see ``docs/PLAN.md``).

* :mod:`studio.stages.interview`: request → validated :class:`~studio.schemas.CreativeBrief`.
* :mod:`studio.stages.research`: brief → retrieved passages, numbered once for the run.
* :mod:`studio.stages.plot`: brief + passages → :class:`~studio.schemas.PlotOutline`.
* :mod:`studio.stages.script`: outline → :class:`~studio.schemas.Script` (writer/critic
  loop with a rubric) → human approval gate.
"""

from studio.stages.interview import (
    InterviewQuestion,
    InterviewResult,
    InterviewStage,
    InterviewStep,
    PendingQuestion,
    pending_question,
)
from studio.stages.plot import PlotResult, PlotStage
from studio.stages.research import ResearchResult, ResearchStage
from studio.stages.script import (
    PendingApproval,
    ScriptApproval,
    ScriptDecision,
    ScriptResult,
    ScriptStage,
    pending_approval,
)

__all__ = [
    "InterviewQuestion",
    "InterviewResult",
    "InterviewStage",
    "InterviewStep",
    "PendingApproval",
    "PendingQuestion",
    "PlotResult",
    "PlotStage",
    "ResearchResult",
    "ResearchStage",
    "ScriptApproval",
    "ScriptDecision",
    "ScriptResult",
    "ScriptStage",
    "pending_approval",
    "pending_question",
]
