"""Minimal artifact-reference types used by the stored message view.

The artifact store itself (``kit/artifacts/``) is a later work item. This module
only fixes the contract the message views need:

* :class:`ArtifactRef`: a pointer to a stored binary (today: an image) with
  enough metadata to describe it when it is not loaded, and an optional expiry
  (context engineering: "artifacts by reference with expiry").
* :data:`ArtifactOffloader`: stores an inline image and returns its reference
  (used when converting to the stored view).
* :data:`ArtifactResolver`: turns a reference back into an image block for the
  model view, or ``None`` if it is not available.

Both callbacks are synchronous so the view conversions stay pure functions. An
async store prefetches instead: :func:`kit.messages.views.collect_artifact_refs`
lists the references, the caller loads them, and passes a dict lookup as the
resolver.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from kit.llm.types import ImageBlock

__all__ = ["ArtifactOffloader", "ArtifactRef", "ArtifactResolver", "require_aware"]


class ArtifactRef(BaseModel):
    """Reference to a binary payload kept outside the conversation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    artifact_id: str = Field(min_length=1)
    media_type: str
    kind: Literal["image"] = "image"
    description: str | None = None
    """Short human/model-readable description (used in placeholders)."""
    size_bytes: int | None = Field(default=None, ge=0)
    expires_at: AwareDatetime | None = None
    """After this instant the model view shows a placeholder instead of the image.
    Must be timezone-aware; stored normalised to UTC."""

    @field_validator("expires_at")
    @classmethod
    def _utc(cls, v: datetime | None) -> datetime | None:
        return v.astimezone(UTC) if v is not None else None

    def expired(self, now: datetime) -> bool:
        """Whether the reference has expired at ``now`` (must be timezone-aware)."""
        return self.expires_at is not None and require_aware(now, "now") >= self.expires_at


def require_aware(value: datetime, name: str) -> datetime:
    """``value`` in UTC; raises ``ValueError`` for a naive datetime (ambiguous instant)."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware datetime, got naive {value!r}")
    return value.astimezone(UTC)


ArtifactOffloader = Callable[[ImageBlock], ArtifactRef | None]
"""Store an inline image; return its reference, or None to keep it inline."""

ArtifactResolver = Callable[[ArtifactRef], ImageBlock | None]
"""Load a referenced image for the model view; None if unavailable (placeholder used)."""
