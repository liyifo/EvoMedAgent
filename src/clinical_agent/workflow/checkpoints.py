from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from clinical_agent.workflow.errors import CheckpointError
from clinical_agent.workflow.state import WorkflowState


def save_checkpoint(state: WorkflowState, path: str | Path) -> Path:
    """Write a WorkflowState checkpoint to JSON."""

    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    try:
        temporary_path.write_text(state.model_dump_json(), encoding="utf-8")
        temporary_path.replace(checkpoint_path)
    except OSError as exc:
        raise CheckpointError(f"Could not write checkpoint to {checkpoint_path}") from exc
    return checkpoint_path


def load_checkpoint(path: str | Path) -> WorkflowState:
    """Load a WorkflowState checkpoint from JSON."""

    checkpoint_path = Path(path)
    try:
        payload = checkpoint_path.read_bytes()
        return WorkflowState.model_validate_json(payload)
    except (OSError, ValidationError) as exc:
        raise CheckpointError(f"Could not load checkpoint from {checkpoint_path}") from exc
