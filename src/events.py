"""Typed, JSON-serializable event schema for one agent turn.

The events are the public contract between the synchronous agent loop and an
interactive runtime (or a future native TUI). Every event carries a ``type``
string matching its wire name, a ``turn_id`` and wall/monotonic timestamps.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field, fields
from typing import Any, ClassVar


class TurnCancelled(Exception):
    """The active turn was cancelled before it could finish."""


@dataclass(frozen=True, kw_only=True)
class Event:
    """Base class for all turn events."""

    EVENT_TYPE: ClassVar[str] = "event"
    turn_id: str = ""
    timestamp: float = field(default_factory=time.time)
    monotonic: float = field(default_factory=time.monotonic)

    @property
    def type(self) -> str:
        return self.EVENT_TYPE

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"type": self.EVENT_TYPE}
        data.update(asdict(self))
        # Drop the class-var placeholder if a subclass forgot to override; not
        # part of fields(), kept only for clarity.
        return data


@dataclass(frozen=True)
class TurnStarted(Event):
    EVENT_TYPE: ClassVar[str] = "turn_started"
    prompt: str = ""


@dataclass(frozen=True)
class ThinkingDelta(Event):
    EVENT_TYPE: ClassVar[str] = "thinking_delta"
    iteration: int = 1
    text: str = ""


@dataclass(frozen=True)
class ThinkingDone(Event):
    EVENT_TYPE: ClassVar[str] = "thinking_done"
    iteration: int = 1
    text: str = ""


@dataclass(frozen=True)
class TextDelta(Event):
    EVENT_TYPE: ClassVar[str] = "text_delta"
    iteration: int = 1
    text: str = ""


@dataclass(frozen=True)
class ToolRequested(Event):
    EVENT_TYPE: ClassVar[str] = "tool_requested"
    call_id: str = ""
    name: str = ""
    summary: str = ""


@dataclass(frozen=True)
class ToolStarted(Event):
    EVENT_TYPE: ClassVar[str] = "tool_started"
    call_id: str = ""
    name: str = ""


@dataclass(frozen=True)
class ToolCompleted(Event):
    EVENT_TYPE: ClassVar[str] = "tool_completed"
    call_id: str = ""
    name: str = ""
    preview: str = ""
    truncated: bool = False
    error: bool = False


@dataclass(frozen=True)
class ApprovalRequested(Event):
    EVENT_TYPE: ClassVar[str] = "approval_requested"
    request_id: str = ""
    category: str = ""
    details: str = ""


@dataclass(frozen=True)
class ApprovalResolved(Event):
    EVENT_TYPE: ClassVar[str] = "approval_resolved"
    request_id: str = ""
    decision: str = "deny"


@dataclass(frozen=True)
class UsageUpdated(Event):
    EVENT_TYPE: ClassVar[str] = "usage_updated"
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    total_tokens: int | None = None
    estimated_input: int | None = None


@dataclass(frozen=True)
class Status(Event):
    EVENT_TYPE: ClassVar[str] = "status"
    message: str = ""


@dataclass(frozen=True)
class PromptQueued(Event):
    EVENT_TYPE: ClassVar[str] = "prompt_queued"
    id: str = ""
    preview: str = ""
    pending: list[dict[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class QueueUpdated(Event):
    EVENT_TYPE: ClassVar[str] = "queue_updated"
    pending: list[dict[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class TurnCompleted(Event):
    EVENT_TYPE: ClassVar[str] = "turn_completed"
    final_text: str = ""
    elapsed_ms: float = 0.0
    cancelled: bool = False


@dataclass(frozen=True)
class TurnError(Event):
    EVENT_TYPE: ClassVar[str] = "turn_error"
    error: str = ""
    elapsed_ms: float = 0.0


EVENT_TYPES = {
    cls.EVENT_TYPE: cls
    for cls in (
        TurnStarted,
        ThinkingDelta,
        ThinkingDone,
        TextDelta,
        ToolRequested,
        ToolStarted,
        ToolCompleted,
        ApprovalRequested,
        ApprovalResolved,
        UsageUpdated,
        Status,
        PromptQueued,
        QueueUpdated,
        TurnCompleted,
        TurnError,
    )
}

EVENT_FIELDS = {cls.__name__: tuple(f.name for f in fields(cls)) for cls in EVENT_TYPES.values()}

__all__ = [
    "TurnCancelled",
    "Event",
    "TurnStarted",
    "ThinkingDelta",
    "ThinkingDone",
    "TextDelta",
    "ToolRequested",
    "ToolStarted",
    "ToolCompleted",
    "ApprovalRequested",
    "ApprovalResolved",
    "UsageUpdated",
    "Status",
    "PromptQueued",
    "QueueUpdated",
    "TurnCompleted",
    "TurnError",
    "EVENT_TYPES",
    "EVENT_FIELDS",
]
