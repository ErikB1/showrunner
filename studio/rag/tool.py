"""The ``retrieve`` tool: hybrid search for agents (read-only).

The model gets the passages rendered as delimited, untrusted reference material with
numbered citations (:func:`~studio.rag.passages.render_passages`); passage ``n`` in the
text is the item with ``rank == n``. The application gets the structured passages as tool
items (citations and per-stage ranks and scores; the executor stores them as JSON data),
for the trace, the eval and the script stage's citation check. Numbers restart at 1 on
every call, so a stage that retrieves several times should collect the passages and
render them once for the writer.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from kit.tools import Tool, ToolOutput, tool
from studio.rag.passages import render_passages
from studio.rag.search import Retriever
from studio.rag.store import SearchFilter

__all__ = ["retrieve_tool"]

MAX_QUERY_CHARS = 500
MAX_K = 10


def retrieve_tool(retriever: Retriever) -> Tool:
    """A ``retrieve`` tool bound to ``retriever``."""

    @tool(side_effect="read")
    async def retrieve(
        query: Annotated[
            str,
            Field(
                min_length=1,
                max_length=MAX_QUERY_CHARS,
                description="What to look up, as a natural-language question or phrase",
            ),
        ],
        k: Annotated[int, Field(ge=1, le=MAX_K, description="How many passages")] = 5,
        user_references_only: Annotated[
            bool, Field(description="Search only the user's own reference material")
        ] = False,
    ) -> ToolOutput:
        """Search the screenwriting, genre and cinematography reference library and the
        user's reference material. Returns numbered passages with their sources; cite
        them as [n]."""
        filters = SearchFilter(user_supplied=True) if user_references_only else None
        passages = await retriever.search(query, k=k, filters=filters)
        return ToolOutput(render_passages(passages), passages)

    return retrieve
