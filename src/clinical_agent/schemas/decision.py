from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from clinical_agent.schemas.evidence import EvidenceItem


CERTAINTY_LEVEL_DEFINITIONS = {
    "high": (
        "Use only when the selected drugs are supported by candidate memory or strong "
        "patient-specific evidence, key evidence sources are consistent, and there is no "
        "important unresolved safety, coverage, or source-policy concern."
    ),
    "medium": (
        "Use when the decision has plausible support but depends on partial evidence, "
        "weak similar-case or history evidence, incomplete tool support, or patient-context "
        "judgment that should be reviewed by the auditor."
    ),
    "low": (
        "Use when evidence is sparse, conflicting, tool-only, history-only, outside candidate "
        "memory, or when important safety, coverage, or source-policy uncertainty remains."
    ),
}


class UnitDecision(BaseModel):
    """Medication decision for one ProblemUnit."""

    model_config = ConfigDict(extra="forbid")

    unit_id: str = Field(description="Problem unit identifier for this decision.")
    recommended_drugs: list[str] = Field(
        default_factory=list,
        description="Medications recommended for this unit.",
    )
    avoided_drugs: list[str] = Field(
        default_factory=list,
        description=(
            "Narrow list of medications that should not be given for this unit under the current "
            "patient condition because of allergy, contraindication, clinically meaningful interaction, "
            "or specific safety risk. Do not include medications merely because they are unselected, "
            "not indicated, redundant, unsupported, deferred, or replaced."
        ),
    )
    certainty_level: Literal["low", "medium", "high"] = Field(
        default="low",
        description=(
            "Discrete certainty level for auditor use. high means selected drugs have "
            "candidate-memory or strong patient-specific support, consistent evidence, "
            "and no important unresolved safety/coverage/source-policy concern. medium "
            "means plausible but partial support, weak similar-case/history evidence, "
            "incomplete tool support, or context-dependent judgment. low means sparse, "
            "conflicting, tool-only, history-only, outside-candidate, or materially "
            "uncertain evidence. Always explain non-high certainty in uncertainty_reasons."
        ),
    )
    uncertainty_reasons: list[str] = Field(
        default_factory=list,
        description="Short reasons explaining residual uncertainty or evidence gaps.",
    )
    evidence: list[EvidenceItem] = Field(
        default_factory=list,
        description=(
            "Concise decision-relevant evidence. Each item must name a source and state "
            "what that source contributed; do not paste raw tool output."
        ),
    )
    unit_rationale: str = Field(
        default="",
        description="Concise rationale for the current unit-level medication decision.",
    )
    original_subplan_rationale: str | None = Field(
        default=None,
        description=(
            "Immutable local rationale produced before case-level reconciliation. "
            "This is workflow provenance, not an additional current rationale."
        ),
    )
    reconciliation_rationale: str | None = Field(
        default=None,
        description=(
            "Unit-specific additions or removals made by case-level reconciliation. "
            "When present, it supersedes conflicting inclusion or exclusion language "
            "in original_subplan_rationale."
        ),
    )


class UnitDecisionDraft(BaseModel):
    """Small LLM contract for medication selection and priority accounting."""

    model_config = ConfigDict(extra="forbid")

    unit_id: str = Field(description="Problem unit identifier.")
    recommended_drugs: list[str] = Field(
        default_factory=list,
        description="Exact allowed medication names selected for this unit.",
    )
    excluded_priority_drugs: list[str] = Field(
        default_factory=list,
        description=(
            "Exact priority names reviewed but not recommended. Every priority option "
            "must appear once across recommended_drugs and this list."
        ),
    )
    unit_rationale: str = Field(
        default="",
        description="Brief selection and exclusion rationale.",
    )


class CaseUnitReconciliation(BaseModel):
    """Final case-level explanation for one problem unit."""

    model_config = ConfigDict(extra="forbid")

    unit_id: str = Field(description="Exact problem unit identifier.")
    recommended_drugs: list[str] = Field(
        default_factory=list,
        description=(
            "Exact final medication names owned by this unit. Across all unit "
            "reconciliations, every case-level recommended drug must appear exactly once."
        ),
    )
    certainty_level: Literal["low", "medium", "high"] = Field(
        default="low",
        description="Final certainty for this reconciled unit decision.",
    )
    evidence: list[EvidenceItem] = Field(
        default_factory=list,
        description=(
            "Concise evidence supporting this unit's final medications. Do not cite "
            "the supervised suggestion itself as patient evidence."
        ),
    )
    unit_rationale: str = Field(
        default="",
        description=(
            "Concise rationale for the final medications assigned to this unit "
            "after case-level reconciliation. Do not repeat the full patient context."
        ),
    )
    uncertainty_reasons: list[str] = Field(
        default_factory=list,
        description=(
            "Short residual uncertainty reasons for this final unit decision. "
            "Use an empty list when no material uncertainty remains."
        ),
    )


class MedicationSuggestionDeviation(BaseModel):
    """One explicit Reconciler deviation from the supervised suggestion."""

    model_config = ConfigDict(extra="forbid")

    drug_name: str = Field(description="Exact supplied medication name.")
    direction: Literal["add", "remove"] = Field(
        description=(
            "add when selected outside the suggestion; remove when a suggested "
            "medication is excluded."
        )
    )
    rationale: str = Field(
        min_length=1,
        description=(
            "Patient- and evidence-specific reason for overriding the supervised "
            "suggestion. An addition must use an explicitly permitted evidence basis; "
            "generic preference, plausibility, cohort rank, local selection, or DDI "
            "minimization alone is insufficient."
        ),
    )


class AuditPatchSuggestionReview(BaseModel):
    """Final Reconciler disposition for one non-binding audit patch suggestion."""

    model_config = ConfigDict(extra="forbid")

    suggestion_id: str = Field(
        min_length=1,
        description="Exact identifier of the supplied audit patch suggestion.",
    )
    disposition: Literal["apply", "reject", "defer"] = Field(
        description=(
            "apply when the suggestion should change the hospitalization medication set; "
            "reject when the supplied evidence does not support the change; defer when the "
            "clinical concern is valid but cannot determine encounter-level exposure."
        ),
    )
    rationale: str = Field(
        min_length=1,
        description=(
            "Patient-specific reason for applying, rejecting, or deferring the suggestion. "
            "The audit or patch suggestion itself is not independent evidence."
        ),
    )


class CaseMedicationSelectionDraft(BaseModel):
    """Case-level reconciliation contract after all local subplans complete."""

    model_config = ConfigDict(extra="forbid")

    recommended_drugs: list[str] = Field(
        default_factory=list,
        description=(
            "Exact allowed medication names selected for the hospitalization-level set."
        ),
    )
    excluded_priority_drugs: list[str] = Field(
        default_factory=list,
        description=(
            "Exact priority medication names reviewed but excluded. Every supplied "
            "priority option must appear once across recommended_drugs and this list."
        ),
    )
    selection_rationale: str = Field(
        default="",
        description="Brief rationale for material global additions and removals.",
    )
    unit_reconciliations: list[CaseUnitReconciliation] = Field(
        default_factory=list,
        description=(
            "Final explanation for each problem unit. When supplied in the prompt, "
            "return exactly one item per problem unit and use the exact unit IDs."
        ),
    )
    suggestion_deviations: list[MedicationSuggestionDeviation] = Field(
        default_factory=list,
        description=(
            "Exactly one row for every final add/remove relative to the supplied "
            "supervised medication suggestion. Empty when no suggestion is supplied "
            "or the final set matches it."
        ),
    )
    audit_patch_reviews: list[AuditPatchSuggestionReview] = Field(
        default_factory=list,
        description=(
            "Exactly one apply/reject/defer review for every supplied non-binding audit "
            "patch suggestion. Empty when no audit review context is supplied."
        ),
    )


class DecisionConflict(BaseModel):
    """Conflict detected while merging unit decisions."""

    model_config = ConfigDict(extra="forbid")

    conflict_id: str = Field(description="Unique conflict identifier.")
    involved_unit_ids: list[str] = Field(
        default_factory=list,
        description="Problem units involved in the conflict.",
    )
    drug_names: list[str] = Field(
        default_factory=list,
        description="Medications involved in the conflict.",
    )
    description: str = Field(description="Concise conflict description.")
    resolution: str | None = Field(
        default=None,
        description="Resolution chosen during global merge, if any.",
    )


class MergedDecision(BaseModel):
    """Global medication decision after merging local unit decisions."""

    model_config = ConfigDict(extra="forbid")

    final_candidate_drugs: list[str] = Field(
        default_factory=list,
        description="Merged candidate medication set.",
    )
    avoided_drugs: list[str] = Field(
        default_factory=list,
        description="Medications avoided after global merge.",
    )
    conflicts: list[DecisionConflict] = Field(
        default_factory=list,
        description="Conflicts detected during global merge.",
    )
