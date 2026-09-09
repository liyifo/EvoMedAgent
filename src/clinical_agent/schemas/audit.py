from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clinical_agent.schemas.evidence import EvidenceItem


class CritiqueSeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


CRITIQUE_SEVERITY_DEFINITIONS = {
    "low": (
        "Minor or monitor-only concern; unlikely to change the medication set immediately, "
        "but useful for documentation or follow-up."
    ),
    "medium": (
        "Clinically relevant concern that may require monitoring, clarification, or bounded "
        "patching, but is not an immediate serious safety threat."
    ),
    "high": (
        "Important safety, coverage, or evidence problem likely to require medication removal, "
        "replanning, or strong justification before summary."
    ),
    "critical": (
        "Immediate or severe patient-safety issue that should block summary until addressed "
        "or explicitly overridden with strong clinical justification."
    ),
}


class PatchActionType(str, Enum):
    REMOVE_DRUG = "remove_drug"
    REPLACE_DRUG = "replace_drug"
    ADD_DRUG = "add_drug"


class CritiqueTemporalScope(str, Enum):
    """Temporal interpretation of a medication concern."""

    OVERLAP_ESTABLISHED = "overlap_established"
    SEQUENTIAL_POSSIBLE = "sequential_possible"
    TIMING_UNCERTAIN = "timing_uncertain"
    NOT_APPLICABLE = "not_applicable"


class CritiqueInteractionScope(str, Enum):
    """Scope at which an interaction or medication relationship was observed."""

    CROSS_UNIT = "cross_unit"
    WITHIN_UNIT = "within_unit"
    GLOBAL_UNCERTAIN = "global_uncertain"
    NOT_APPLICABLE = "not_applicable"


class CritiqueSetChangeEligibility(str, Enum):
    """Whether the critique may justify changing the encounter medication set."""

    ALLOWED = "allowed"
    DEFER = "defer"
    MONITOR_ONLY = "monitor_only"


class CritiqueEvidenceStrength(str, Enum):
    """Strength of evidence supporting an executable medication-set change."""

    WEAK = "weak"
    MODERATE = "moderate"
    STRONG = "strong"
    EXPLICIT = "explicit"


class AuditCritique(BaseModel):
    """Structured critique produced by the auditor."""

    model_config = ConfigDict(extra="forbid")

    critique_id: str = Field(description="Unique identifier for this critique.")
    target_unit_id: str | None = Field(
        default=None,
        description="Problem unit targeted by the critique, when applicable.",
    )
    severity: CritiqueSeverity = Field(
        description=(
            "Severity of the critique. low = minor or monitor-only concern; medium = "
            "clinically relevant concern that may require monitoring, clarification, or "
            "bounded patching; high = important safety, coverage, or evidence problem "
            "likely to require medication removal, replanning, or strong justification; "
            "critical = immediate or severe patient-safety issue that should block summary "
            "until addressed or explicitly overridden."
        ),
    )
    issue_type: str = Field(description="Structured issue category or short label.")
    message: str = Field(description="Concise critique message.")
    suggested_action_type: PatchActionType | None = Field(
        default=None,
        description=(
            "Optional non-binding correction direction for the Patch Executor. "
            "This is not a final patch action."
        ),
    )
    suggested_resolution: str | None = Field(
        default=None,
        description=(
            "Optional concise explanation of the likely resolution direction, "
            "for example remove one interacting drug, request replan, monitor, "
            "or defer with justification."
        ),
    )
    temporal_scope: CritiqueTemporalScope = Field(
        default=CritiqueTemporalScope.TIMING_UNCERTAIN,
        description=(
            "Temporal interpretation of the concern. Use overlap_established only when supplied "
            "evidence supports clinically meaningful concurrent exposure; use sequential_possible or "
            "timing_uncertain when encounter-level order is unknown; use not_applicable for non-temporal concerns."
        ),
    )
    interaction_scope: CritiqueInteractionScope = Field(
        default=CritiqueInteractionScope.GLOBAL_UNCERTAIN,
        description=(
            "Whether the concern is cross_unit, within_unit, globally uncertain, or not an interaction. "
            "A static DDI result alone must not be labeled cross_unit or overlap_established."
        ),
    )
    set_change_eligibility: CritiqueSetChangeEligibility = Field(
        default=CritiqueSetChangeEligibility.DEFER,
        description=(
            "Whether this critique is strong enough to change the hospitalization-wide medication set. "
            "Use defer or monitor_only for documentation, temporary holds, uncertain timing, or possible sequential use."
        ),
    )
    evidence_strength: CritiqueEvidenceStrength = Field(
        default=CritiqueEvidenceStrength.WEAK,
        description=(
            "Strength of patient-specific evidence for a medication-set change: weak, moderate, strong, or explicit. "
            "Explicit is reserved for directly documented allergy, absolute contraindication, or equivalent evidence."
        ),
    )
    evidence: list[EvidenceItem] = Field(
        default_factory=list,
        description="Concise source-grounded evidence supporting this critique.",
    )


class PatchAction(BaseModel):
    """Direct medication patch selected by the attending patch executor."""

    model_config = ConfigDict(extra="forbid")

    action_type: PatchActionType = Field(
        description="Direct medication patch action: remove_drug, replace_drug, or add_drug."
    )
    target_unit_id: str | None = Field(
        default=None,
        description="Problem unit targeted by this patch action.",
    )
    drug_name: str | None = Field(
        default=None,
        description="Medication targeted by this patch action.",
    )
    replacement_drug_name: str | None = Field(
        default=None,
        description="Replacement medication for replace_drug actions.",
    )
    mark_as_avoided: bool = Field(
        default=False,
        description=(
            "Whether the removed medication is unsafe or unacceptable for the target unit and "
            "must be recorded in that unit's avoided_drugs. False means only remove or replace it."
        ),
    )
    source_critique_ids: list[str] = Field(
        default_factory=list,
        description="Audit critique IDs whose evidence directly supports this patch action.",
    )
    source_batch_id: str | None = Field(
        default=None,
        description=(
            "Calibrated patch-batch ID when this action comes from a validated "
            "supervised correction instead of an audit critique."
        ),
    )
    reason: str = Field(description="Reason the patch action is required.")
    priority: int = Field(
        default=0,
        description="Patch priority where larger values indicate higher urgency.",
    )


class CalibratedPatchBatch(BaseModel):
    """Atomic medication correction proposed by a held-out calibrated model."""

    model_config = ConfigDict(extra="forbid")

    contract_version: int = Field(
        default=1,
        description="Calibrated medication patch contract version.",
    )
    batch_id: str = Field(description="Unique patch-batch identifier for this case.")
    source_model: str = Field(
        description="Versioned supervised model or ensemble that produced the batch."
    )
    baseline_signature: str = Field(
        min_length=64,
        max_length=64,
        description="SHA-256 signature of the medication set reviewed by the model.",
    )
    proposed_medications: list[str] = Field(
        description="Exact candidate-constrained encounter medication set after all actions."
    )
    patch_actions: list[PatchAction] = Field(
        default_factory=list,
        description="Unit-addressed actions whose atomic result is proposed_medications.",
    )
    validation_case_count: int = Field(
        gt=0,
        description="Held-out validation cases used to qualify this correction policy.",
    )
    validation_jaccard_delta: float = Field(
        gt=0.0,
        description="Held-out validation Jaccard gain over the unpatched baseline.",
    )
    validation_ddi_delta: float = Field(
        le=0.0,
        description="Held-out validation DDI change; positive values are forbidden.",
    )
    case_ddi_policy: Literal["monitor", "non_increasing"] = Field(
        default="monitor",
        description=(
            "monitor preserves the validation-qualified batch and records per-case DDI; "
            "non_increasing atomically rejects a batch that raises per-case DDI."
        ),
    )
    candidate_constrained: bool = Field(
        default=True,
        description="Must be true: additions and replacements remain in current candidates.",
    )
    test_labels_used: bool = Field(
        default=False,
        description="Must be false: evaluation labels cannot be embedded in a patch batch.",
    )

    @model_validator(mode="after")
    def validate_safety_contract(self) -> "CalibratedPatchBatch":
        if self.contract_version != 1:
            raise ValueError("unsupported calibrated patch contract version")
        if not self.candidate_constrained:
            raise ValueError("calibrated patch batch must be candidate constrained")
        if self.test_labels_used:
            raise ValueError("calibrated patch batch cannot use evaluation labels")
        normalized = {
            " ".join(value.strip().casefold().split())
            for value in self.proposed_medications
            if value.strip()
        }
        if len(normalized) != len(self.proposed_medications):
            raise ValueError("proposed_medications contain empty or duplicate names")
        if not self.patch_actions:
            raise ValueError("calibrated patch batch requires at least one action")
        if any(
            action.source_batch_id not in {None, self.batch_id}
            for action in self.patch_actions
        ):
            raise ValueError("patch action source_batch_id does not match its batch")
        if any(action.source_critique_ids for action in self.patch_actions):
            raise ValueError("calibrated patch actions cannot claim audit critiques")
        return self


class PatchDecision(BaseModel):
    """Global patch decision made after reviewing all audit critiques."""

    model_config = ConfigDict(extra="forbid")

    patch_actions: list[PatchAction] = Field(
        default_factory=list,
        description="Patch actions selected after globally weighing all critiques.",
    )
    rationale: str = Field(
        default="",
        description="Concise attending-level rationale for the selected patch actions.",
    )
    accepted_critique_ids: list[str] = Field(
        default_factory=list,
        description="Critique identifiers that directly motivated patch actions.",
    )
    deferred_critique_ids: list[str] = Field(
        default_factory=list,
        description="Critique identifiers intentionally deferred or monitored.",
    )
    residual_risks: list[str] = Field(
        default_factory=list,
        description="Remaining risks after the selected patch plan.",
    )
    conflict_notes: list[str] = Field(
        default_factory=list,
        description=(
            "Concise notes explaining how conflicting critiques or patch directions "
            "were reconciled."
        ),
    )


class PatchedUnitNarrative(BaseModel):
    """Patch-owned explanation for one already-mutated unit decision."""

    model_config = ConfigDict(extra="forbid")

    unit_id: str = Field(description="Exact identifier of the patched problem unit.")
    recommended_drugs: list[str] = Field(
        description="Exact echo of the supplied patch-adjusted medications."
    )
    avoided_drugs: list[str] = Field(
        description="Exact echo of the supplied patch-adjusted avoidance list."
    )
    certainty_level: Literal["low", "medium", "high"] = Field(
        description="Updated certainty after applying the approved patch."
    )
    uncertainty_reasons: list[str] = Field(
        default_factory=list,
        description="Residual uncertainty reasons for the patch-adjusted decision.",
    )
    unit_rationale: str = Field(
        min_length=1,
        description="Complete current rationale after applying the approved patch.",
    )
    patch_rationale: str = Field(
        min_length=1,
        description="Concise explanation of what the approved patch changed in this unit.",
    )


class PatchNarrativeResult(BaseModel):
    """Constrained narrative repair for every unit changed by one patch batch."""

    model_config = ConfigDict(extra="forbid")

    units: list[PatchedUnitNarrative] = Field(
        default_factory=list,
        description="Narrative repairs for exactly the units changed by the patch batch.",
    )


class AuditLevelResult(BaseModel):
    """Audit result for a specific audit level or checker."""

    model_config = ConfigDict(extra="forbid")

    audit_level: str = Field(description="Audit level or checker name.")
    passed: bool = Field(description="Whether this audit level passed.")
    critiques: list[AuditCritique] = Field(
        default_factory=list,
        description="Critiques produced at this audit level.",
    )
    reviewed_calibrated_batch_id: str | None = Field(
        default=None,
        description=(
            "Exact calibrated patch-batch ID reviewed by this gate, or null when no "
            "batch was supplied."
        ),
    )
    calibrated_batch_verdict: Literal["not_applicable", "approve", "veto"] = Field(
        default="not_applicable",
        description=(
            "Gate disposition for the supplied calibrated batch. Veto requires a "
            "high/critical, strongly evidenced patient-specific critique."
        ),
    )
    calibrated_batch_reason: str = Field(
        default="",
        description="Concise reason for the calibrated-batch verdict.",
    )


class AuditResult(BaseModel):
    """Complete structured audit result."""

    model_config = ConfigDict(extra="forbid")

    passed: bool = Field(description="Whether the audited decision passed.")
    critiques: list[AuditCritique] = Field(
        default_factory=list,
        description="Structured critiques produced by the audit.",
    )
    audit_level_results: list[AuditLevelResult] = Field(
        default_factory=list,
        description="Per-level audit results.",
    )


def scope_audit_critique_ids(
    audit: AuditResult,
    *,
    loop_index: int,
) -> AuditResult:
    """Assign compact IDs that are unique across audit rounds and gates."""

    gate_abbreviations = {
        "hard_safety_gate": "hs",
        "clinical_adequacy_gate": "ca",
        "evidence_coherence_gate": "ec",
    }
    scoped_levels: list[AuditLevelResult] = []
    for level_index, level_result in enumerate(audit.audit_level_results, start=1):
        gate = gate_abbreviations.get(level_result.audit_level, f"g{level_index}")
        critiques = [
            critique.model_copy(
                update={
                    "critique_id": f"a{loop_index + 1}-{gate}-{index:02d}"
                }
            )
            for index, critique in enumerate(level_result.critiques, start=1)
        ]
        scoped_levels.append(
            level_result.model_copy(
                update={
                    "passed": not critiques,
                    "critiques": critiques,
                }
            )
        )

    if scoped_levels:
        critiques = [
            critique
            for level_result in scoped_levels
            for critique in level_result.critiques
        ]
        return audit.model_copy(
            update={
                "passed": not critiques,
                "critiques": critiques,
                "audit_level_results": scoped_levels,
            }
        )

    critiques = [
        critique.model_copy(
            update={"critique_id": f"a{loop_index + 1}-g-{index:02d}"}
        )
        for index, critique in enumerate(audit.critiques, start=1)
    ]
    return audit.model_copy(update={"passed": not critiques, "critiques": critiques})
