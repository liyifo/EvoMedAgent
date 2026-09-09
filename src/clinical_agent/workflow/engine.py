from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from clinical_agent.schemas.trace import TraceEvent, TraceEventType
from clinical_agent.workflow.checkpoints import save_checkpoint
from clinical_agent.workflow.errors import DuplicateStepError, InvalidStepResultError
from clinical_agent.workflow.state import WorkflowState, WorkflowStatus


WorkflowStep = Callable[[WorkflowState], WorkflowState]


class WorkflowEngine:
    """Small sequential workflow engine with trace events and checkpoints."""

    def __init__(self, *, checkpoint_dir: str | Path | None = None) -> None:
        self._steps: list[tuple[str, WorkflowStep]] = []
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None

    @property
    def steps(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self._steps)

    def register_step(self, name: str, step: WorkflowStep) -> None:
        if name in self.steps:
            raise DuplicateStepError(f"Workflow step already registered: {name}")
        self._steps.append((name, step))

    def run(self, state: WorkflowState) -> WorkflowState:
        state.status = WorkflowStatus.RUNNING
        state.error = None

        for step_name, step in self._steps:
            self._append_trace(
                state,
                TraceEventType.STEP_STARTED,
                step_name=step_name,
                message=f"Started workflow step: {step_name}",
            )
            try:
                next_state = step(state)
                if not isinstance(next_state, WorkflowState):
                    raise InvalidStepResultError(
                        f"Step {step_name!r} returned {type(next_state).__name__}, expected WorkflowState."
                    )
                state = next_state
                self._append_trace(
                    state,
                    TraceEventType.STEP_COMPLETED,
                    step_name=step_name,
                    message=f"Completed workflow step: {step_name}",
                )
                self._checkpoint_after_step(state, step_name)
            except Exception as exc:
                state.status = WorkflowStatus.FAILED
                state.error = {
                    "failed_step": step_name,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
                self._append_trace(
                    state,
                    TraceEventType.STEP_FAILED,
                    step_name=step_name,
                    message=f"Failed workflow step: {step_name}",
                    payload=state.error,
                )
                self._checkpoint_after_step(state, step_name)
                return state

        state.status = WorkflowStatus.COMPLETED
        return state

    def save_checkpoint(self, state: WorkflowState, path: str | Path) -> Path:
        checkpoint_path = save_checkpoint(state, path)
        self._append_trace(
            state,
            TraceEventType.CHECKPOINT_WRITTEN,
            message=f"Wrote checkpoint: {checkpoint_path}",
            payload={"path": str(checkpoint_path)},
        )
        save_checkpoint(state, checkpoint_path)
        return checkpoint_path

    def _checkpoint_after_step(self, state: WorkflowState, step_name: str) -> None:
        if self.checkpoint_dir is None:
            return
        checkpoint_path = self.checkpoint_dir / f"{state.run_id}_{step_name}.json"
        save_checkpoint(state, checkpoint_path)
        self._append_trace(
            state,
            TraceEventType.CHECKPOINT_WRITTEN,
            step_name=step_name,
            message=f"Wrote checkpoint after step: {step_name}",
            payload={"path": str(checkpoint_path)},
        )
        save_checkpoint(state, checkpoint_path)

    @staticmethod
    def _append_trace(
        state: WorkflowState,
        event_type: TraceEventType,
        *,
        step_name: str | None = None,
        message: str = "",
        payload: dict | None = None,
    ) -> None:
        state.trace_events.append(
            TraceEvent(
                event_id=f"trace-{uuid4()}",
                run_id=state.run_id,
                event_type=event_type,
                step_name=step_name,
                timestamp_utc=_utc_now(),
                message=message,
                payload=payload or {},
            )
        )


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")
