from __future__ import annotations


class WorkflowError(RuntimeError):
    """Base error raised by the workflow engine."""


class DuplicateStepError(WorkflowError):
    """Raised when registering a step name more than once."""


class InvalidStepResultError(WorkflowError):
    """Raised when a workflow step does not return WorkflowState."""


class CheckpointError(WorkflowError):
    """Raised when checkpoint serialization or loading fails."""
