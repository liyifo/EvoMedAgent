from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from clinical_agent.schemas.audit import AuditResult, PatchAction
from clinical_agent.schemas.decision import MergedDecision, UnitDecision
from clinical_agent.schemas.evolve import CaseCard
from clinical_agent.schemas.memory import MemoryBundle
from clinical_agent.schemas.patient import PatientState
from clinical_agent.schemas.planning import PlanOutput
from clinical_agent.schemas.summarize import FinalRecommendation
from clinical_agent.schemas.trace import TraceEvent


class WorkflowStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class WorkflowState(BaseModel):
    """Mutable state passed between workflow steps."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(description="Unique identifier for this workflow run.")
    patient_state: PatientState | None = Field(
        default=None,
        description="Standardized patient state used as workflow input.",
    )
    plan_output: PlanOutput | None = Field(
        default=None,
        description="Planner output once planning has completed.",
    )
    memory_bundles_by_unit: dict[str, MemoryBundle] = Field(
        default_factory=dict,
        description="Memory bundles keyed by problem unit identifier.",
    )
    unit_decisions: list[UnitDecision] = Field(
        default_factory=list,
        description="Local unit decisions produced by sub-plan execution.",
    )
    merged_decision: MergedDecision | None = Field(
        default=None,
        description="Merged global medication decision.",
    )
    audit_history: list[AuditResult] = Field(
        default_factory=list,
        description="Audit results recorded over the workflow run.",
    )
    patch_history: list[PatchAction] = Field(
        default_factory=list,
        description="Patch actions applied or requested over the workflow run.",
    )
    final_recommendation: FinalRecommendation | None = Field(
        default=None,
        description="Final recommendation produced at the end of the workflow.",
    )
    case_card: CaseCard | None = Field(
        default=None,
        description="Offline case card produced for evolver workflows.",
    )
    workspace: dict[str, Any] = Field(
        default_factory=dict,
        description="Scratch workspace for JSON-serializable intermediate values.",
    )
    trace_events: list[TraceEvent] = Field(
        default_factory=list,
        description="Trace events emitted by the workflow engine and modules.",
    )
    status: WorkflowStatus = Field(
        default=WorkflowStatus.PENDING,
        description="Current workflow run status.",
    )
    error: dict[str, Any] | None = Field(
        default=None,
        description="Structured error details when the workflow fails.",
    )
