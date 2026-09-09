from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TraceEventType(str, Enum):
    STEP_STARTED = "step_started"
    STEP_COMPLETED = "step_completed"
    STEP_FAILED = "step_failed"
    TOOL_CALLED = "tool_called"
    PATCH_APPLIED = "patch_applied"
    CHECKPOINT_WRITTEN = "checkpoint_written"


class TraceEvent(BaseModel):
    """JSON-serializable event emitted by workflow components."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(description="Unique trace event identifier.")
    run_id: str = Field(description="Workflow run identifier.")
    event_type: TraceEventType = Field(description="Trace event category.")
    step_name: str | None = Field(
        default=None,
        description="Workflow step name associated with this event.",
    )
    timestamp_utc: str = Field(description="UTC timestamp string for the event.")
    message: str = Field(
        default="",
        description="Human-readable event message.",
    )
    payload: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional JSON-serializable event payload.",
    )
