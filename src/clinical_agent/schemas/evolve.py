from __future__ import annotations

from enum import Enum
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clinical_agent.schemas.audit import AuditCritique, PatchAction
from clinical_agent.schemas.tools import ToolCallRecord, ToolResult
from clinical_agent.schemas.decision import UnitDecision
from clinical_agent.schemas.planning import ProblemUnit
from clinical_agent.schemas.strict import JsonEncodedObject, JsonEncodedObjectOrText
from clinical_agent.schemas.memory import (
    CandidateMedication,
    PreferenceAction,
    RuleClinicalFactors,
    RuleEntityCondition,
)


class FailureType(str, Enum):
    DECOMPOSITION_MISS = "decomposition_miss"
    CANDIDATE_MISS = "candidate_miss"
    SELECTION_MISS = "selection_miss"
    SAFETY_MISS = "safety_miss"
    REASONING_MISS = "reasoning_miss"


class EvolvableModule(str, Enum):
    PLANNER = "planner"
    SUBPLAN = "subplan"
    AUDITOR = "auditor"
    PATCH = "patch"


class ModuleBehaviorCategory(str, Enum):
    """Stable module-level behavior categories used for cross-case support."""

    DECOMPOSITION_POLICY = "decomposition_policy"
    CANDIDATE_BOUNDARY = "candidate_boundary"
    TEMPORAL_SCOPE = "temporal_scope"
    EVIDENCE_GROUNDING = "evidence_grounding"
    SAFETY_INTERPRETATION = "safety_interpretation"
    CRITIQUE_PRIORITIZATION = "critique_prioritization"
    PATCH_CONFLICT_RESOLUTION = "patch_conflict_resolution"
    UNIT_SCOPE = "unit_scope"
    MEDICATION_SET_CONSISTENCY = "medication_set_consistency"
    OTHER = "other"


class MemoryLayer(str, Enum):
    CANDIDATE = "candidate"
    EXPERIENTIAL = "experiential"
    STRATEGIC = "strategic"
    GENERAL_HEURISTIC = "general_heuristic"


class ExperientialMemoryScope(str, Enum):
    """Clinical ownership of an experiential-memory mutation."""

    ANCHOR_GENERAL = "anchor_general"
    ANCHOR_JOINT_FOR_TARGET = "anchor_joint_for_target"
    TARGET_GENERAL = "target_general"
    DRUG_PAIR = "drug_pair"


class MemoryMutationAction(str, Enum):
    ADD = "add"
    REFINE = "refine"
    SPLIT = "split"
    MERGE = "merge"
    DELETE = "delete"
    RETIRE = "retire"


class ProposalActionType(str, Enum):
    ADD_CANDIDATE = "add_candidate"
    DOWNRANK_CANDIDATE = "downrank_candidate"
    ADD_EXPERIENTIAL_RULE = "add_experiential_rule"
    SPLIT_EXPERIENTIAL_RULE = "split_experiential_rule"
    RETIRE_RULE = "retire_rule"
    PATCH_STRATEGY_TEMPLATE = "patch_strategy_template"
    ADD_GENERAL_HEURISTIC = "add_general_heuristic"


class ProposalStatus(str, Enum):
    PROPOSED = "proposed"
    VALIDATED = "validated"
    REJECTED = "rejected"
    COMMITTED = "committed"


class CaseCard(BaseModel):
    """Offline case record used as input to failure attribution."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(description="Unique identifier for this case card.")
    patient_id: str = Field(description="Patient identifier associated with the case.")
    visit_id: str = Field(description="Target visit identifier associated with the case.")
    dataset_name: str = Field(description="Dataset name for the case.")
    input_summary: dict[str, Any] = Field(
        default_factory=dict,
        description="Compact JSON-serializable summary of the case input.",
    )
    problem_units: list[ProblemUnit] = Field(
        default_factory=list,
        description="Problem units produced for this case.",
    )
    candidate_sets: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Candidate medications keyed by problem unit identifier.",
    )
    entity_candidate_sets: dict[str, dict[str, list[str]]] = Field(
        default_factory=dict,
        description=(
            "Candidate medications keyed first by problem unit and then by "
            "diagnosis:<name> or procedure:<name>."
        ),
    )
    unit_decisions: list[UnitDecision] = Field(
        default_factory=list,
        description="Unit decisions produced by the online workflow.",
    )
    predicted_medications: list[str] = Field(
        default_factory=list,
        description="Final medications predicted by the workflow.",
    )
    true_medications: list[str] = Field(
        default_factory=list,
        description="Ground-truth medication labels for offline comparison.",
    )
    missing_true_drugs: list[str] = Field(
        default_factory=list,
        description="Ground-truth medications absent from the prediction.",
    )
    extra_predicted_drugs: list[str] = Field(
        default_factory=list,
        description="Predicted medications absent from the ground truth.",
    )
    audit_critiques: list[AuditCritique] = Field(
        default_factory=list,
        description="Auditor critiques recorded for the case.",
    )
    patch_actions: list[PatchAction] = Field(
        default_factory=list,
        description="Patch actions recorded for the case.",
    )


class DrugEntityAttribution(BaseModel):
    """One medication-to-entity relation produced during label bootstrap."""

    model_config = ConfigDict(extra="forbid")

    entity_type: Literal["diagnosis", "procedure"] = Field(
        description="Type of current-visit entity associated with the medication."
    )
    entity_name: str = Field(
        description="Exact diagnosis or procedure name from the current visit."
    )
    attribution_confidence: Literal["low", "medium", "high"] = Field(
        default="medium",
        description="Confidence in this specific medication-to-entity relation."
    )
    rationale: str = Field(
        default="",
        max_length=200,
        description="Concise reason for this medication-to-entity relation."
    )
    uncertainty_reasons: list[str] = Field(
        default_factory=list,
        description="Short uncertainty notes when relation confidence is not high."
    )


class LabelDrugAttribution(BaseModel):
    """All entity relations assigned to one ground-truth medication label."""

    model_config = ConfigDict(extra="forbid")

    drug_name: str = Field(description="Ground-truth medication label to attribute.")
    attributions: list[DrugEntityAttribution] = Field(
        default_factory=list,
        description="Entity-specific relations for this medication."
    )


class LabelAwareBootstrapOutput(BaseModel):
    """LLM output for Phase-1 entity-level label medication attribution."""

    model_config = ConfigDict(extra="forbid")

    drug_attributions: list[LabelDrugAttribution] = Field(
        default_factory=list,
        description="One medication object per label, containing entity-specific relations.",
    )


class BootstrapCaseAnalysis(BaseModel):
    """Lightweight label-aware case analysis for Phase-1 memory initialization."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(description="Bootstrap case identifier.")
    patient_id: str = Field(description="Patient identifier.")
    visit_id: str = Field(description="Target visit identifier.")
    dataset_name: str = Field(description="Dataset name.")
    diagnoses: list[str] = Field(
        default_factory=list,
        description="Current-visit diagnosis names used to count eligible cases.",
    )
    procedures: list[str] = Field(
        default_factory=list,
        description="Current-visit procedure names used to count eligible cases.",
    )
    true_medications: list[str] = Field(
        default_factory=list,
        description="Ground-truth medications used as labels.",
    )
    drug_attributions: list[LabelDrugAttribution] = Field(
        default_factory=list,
        description="Medication-to-entity attributions used for aggregation.",
    )
    tool_calls: list[ToolCallRecord] = Field(
        default_factory=list,
        description="Bounded supplemental tool calls made before label attribution.",
    )
    tool_results: list[ToolResult] = Field(
        default_factory=list,
        description="Supplemental tool results supplied to the attribution backbone.",
    )
    bootstrap_version: int = Field(
        default=1,
        ge=1,
        description="Bootstrap checkpoint contract version; version 2 includes tool-use traces.",
    )


class BootstrapMemoryBuildResult(BaseModel):
    """Summary of a Phase-1 label-driven memory initialization run."""

    model_config = ConfigDict(extra="forbid")

    processed_cases: int = Field(ge=0, description="Number of records processed.")
    used_label_cases: int = Field(ge=0, description="Number of records with usable labels.")
    output_memory_path: str = Field(description="Path where the initialized memory JSON was written.")
    candidate_entry_count: int = Field(ge=0, description="Number of candidate entries written.")
    experiential_rule_count: int = Field(ge=0, description="Number of experiential rules written.")
    skipped_cases: int = Field(ge=0, description="Number of records skipped.")
    failed_cases: int = Field(default=0, ge=0, description="Number of records that failed Phase-1 analysis.")
    failed_cases_path: str | None = Field(
        default=None,
        description="Optional JSONL path containing failed Phase-1 case diagnostics.",
    )
    warnings: list[str] = Field(default_factory=list, description="Run-level warnings.")


class TestTimeLearningMode(str, Enum):
    FROZEN = "frozen"
    LEARNING = "learning"


class EvolverBatchResult(BaseModel):
    """Summary of a Phase-2 test-time/batch evolution run."""

    model_config = ConfigDict(extra="forbid")

    case_count: int = Field(ge=0, description="Number of CaseCards processed.")
    failure_count: int = Field(ge=0, description="Number of FailureCards produced.")
    proposal_count: int = Field(ge=0, description="Number of proposals generated.")
    validation_count: int = Field(ge=0, description="Number of validation results produced.")
    committed_count: int = Field(ge=0, description="Number of committed memory updates.")
    buffered_failure_count: int = Field(
        default=0,
        ge=0,
        description="Failure count in the persistent buffer after adding this batch.",
    )
    selected_failure_count: int = Field(
        default=0,
        ge=0,
        description="Buffered failures selected for this evolve attempt.",
    )
    remaining_buffered_failure_count: int = Field(
        default=0,
        ge=0,
        description="Failures retained after committed proposals are removed.",
    )
    trigger_reason: Literal[
        "not_triggered",
        "full_dataset",
        "global_failure_threshold",
        "anchor_failure_threshold",
    ] = Field(default="not_triggered", description="Reason this batch did or did not evolve.")
    processed_group_keys: list[str] = Field(
        default_factory=list,
        description="Evolution-group keys analyzed in this run.",
    )
    warnings: list[str] = Field(default_factory=list, description="Batch-level warnings.")
    failure_cards: list[FailureCard] = Field(default_factory=list, description="FailureCards generated.")
    module_observations: list[ModuleObservationCard] = Field(
        default_factory=list,
        description="High-impact module observations emitted during case attribution.",
    )
    proposals: list[MemoryUpdateProposal] = Field(default_factory=list, description="Generated proposals.")
    validation_results: list[ProposalValidationResult] = Field(default_factory=list, description="Validation results.")
    commits: list[MemoryCommitRecord] = Field(default_factory=list, description="Committed records.")
    output_memory_path: str | None = Field(
        default=None,
        description="Materialized next-memory path when this run produced a memory version.",
    )


class TrainingEvolutionResult(BaseModel):
    """Train-time evolution result: label bootstrap plus optional pipeline replay evolution."""

    model_config = ConfigDict(extra="forbid")

    bootstrap_result: BootstrapMemoryBuildResult = Field(description="Phase-1 label-driven bootstrap result.")
    batch_result: EvolverBatchResult | None = Field(
        default=None,
        description="Phase-2 batch evolution result after training pipeline replay, if run.",
    )
    replay_case_count: int = Field(ge=0, description="Number of replayed WorkflowStates/CaseCards consumed.")
    mode: str = Field(description="train-time mode: bootstrap_only or bootstrap_plus_pipeline_replay.")
    warnings: list[str] = Field(default_factory=list, description="Train-time evolution warnings.")


class TestTimeLearningResult(BaseModel):
    """Test-time policy result for frozen memory or delayed learning."""

    model_config = ConfigDict(extra="forbid")

    mode: TestTimeLearningMode = Field(description="Test-time memory policy mode.")
    case_count: int = Field(ge=0, description="Number of test cases considered.")
    batch_result: EvolverBatchResult | None = Field(
        default=None,
        description="Batch evolution result when test-time learning is enabled.",
    )
    changelog_path: str | None = Field(default=None, description="Changelog path written by test-time learning.")
    warnings: list[str] = Field(default_factory=list, description="Test-time learning warnings.")


class FailureClinicalObservation(BaseModel):
    """One detailed case observation retained for EvolutionGroup examples."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(
        max_length=120,
        description=(
            "Stable supplied lab, allergy, or medication name; do not include the current "
            "value or visit relation in this field."
        ),
    )
    observed_value: str = Field(
        max_length=240,
        description="Concise case-specific value or history relation retained for LLM review.",
    )


class FailureClinicalFactors(BaseModel):
    """Detailed, categorized clinical context for one selection failure."""

    model_config = ConfigDict(extra="forbid")

    abnormal_labs: list[FailureClinicalObservation] = Field(
        default_factory=list,
        description=(
            "Only abnormal lab items that materially explain the failure. Copy the stable item "
            "name and retain the supplied result in observed_value."
        ),
    )
    allergies: list[FailureClinicalObservation] = Field(
        default_factory=list,
        description="Only explicitly documented allergies that materially explain the failure.",
    )
    historical_medications: list[FailureClinicalObservation] = Field(
        default_factory=list,
        description=(
            "Only prior-visit medications that materially explain the failure, including the "
            "relevant visit relation in observed_value."
        ),
    )


class FailureConditions(BaseModel):
    """Structured patient context that qualifies a medication-selection gap."""

    model_config = ConfigDict(extra="forbid")

    all_of: list[RuleEntityCondition] = Field(
        default_factory=list,
        description="Diagnosis or procedure conditions that must all be present.",
    )
    any_of: list[RuleEntityCondition] = Field(
        default_factory=list,
        description="Diagnosis or procedure conditions where at least one must be present.",
    )
    none_of: list[RuleEntityCondition] = Field(
        default_factory=list,
        description="Diagnosis or procedure conditions that must all be absent.",
    )
    clinical_factors: FailureClinicalFactors = Field(
        default_factory=FailureClinicalFactors,
        description=(
            "Detailed categorized lab, allergy, and prior-medication observations that directly "
            "explain this medication-selection failure."
        ),
    )


class FailureAttributionItem(BaseModel):
    """One unit-specific failure attribution produced from a complete CaseCard."""

    model_config = ConfigDict(extra="forbid")

    affected_unit_id: str | None = Field(
        default=None,
        description="Exact affected unit identifier, or null when a decomposition failure concerns an unassigned entity.",
    )
    failure_type: FailureType = Field(description="Failure category.")
    target_entity_type: Literal["diagnosis", "procedure", "drug_pair"] = Field(
        description=(
            "Exact supplied diagnosis/procedure type, or drug_pair only for a "
            "safety_miss. A reasoning_miss uses the affected unit's anchor entity."
        )
    )
    target_entity_name: str = Field(
        description=(
            "Exact supplied diagnosis/procedure name, or a pipe-separated drug pair. "
            "A reasoning_miss copies the affected unit's exact anchor entity name."
        )
    )
    affected_drug: str | None = Field(
        default=None,
        description=(
            "Exact missing or extra medication name for candidate_miss or selection_miss; "
            "otherwise null."
        ),
    )
    affected_regimen: list[str] = Field(
        default_factory=list,
        max_length=8,
        description=(
            "Optional supplied-drug regimen linking gaps in one decision-linked combination, "
            "replacement, or documented hospitalization sequence. Co-occurrence or shared "
            "clinical context alone is insufficient. It must include affected_drug, and every "
            "linked gap should use the same complete regimen. Leave empty when uncertain or independent."
        ),
    )
    selection_direction: Literal["missing", "extra", "not_applicable"] = Field(
        default="not_applicable",
        description="Whether the medication gap is a false negative, false positive, or not applicable."
    )
    conditions: FailureConditions = Field(
        default_factory=FailureConditions,
        description=(
            "Structured entity and clinical-factor context for selection_miss; leave empty for "
            "an ordinary selection gap and for every other failure type."
        ),
    )
    critique_ids: list[str] = Field(
        default_factory=list,
        description="Auditor critique identifiers explained by this failure."
    )
    observed_gap: str = Field(
        max_length=500,
        description="Concise description of the attributable error."
    )
    relevant_context: JsonEncodedObjectOrText = Field(
        default="",
        description=(
            "Concise patient, unit, rationale, and evidence context relevant to this failure. "
            "Plain text or a JSON-encoded object string is accepted."
        ),
    )


class ModuleObservationItem(BaseModel):
    """One high-impact module behavior problem observed during case attribution."""

    model_config = ConfigDict(extra="forbid")

    module: EvolvableModule = Field(description="Pipeline module responsible for the behavior.")
    behavior_category: ModuleBehaviorCategory = Field(
        description="Stable module-behavior category used for cross-case support counting."
    )
    issue: str = Field(
        max_length=240,
        description="Concise recurring-capable behavior problem, not a style complaint.",
    )
    expected_impact: str = Field(
        max_length=240,
        description="How the issue can materially harm Jaccard, F1, or DDI rate.",
    )
    affected_unit_ids: list[str] = Field(
        default_factory=list,
        description="Supplied unit IDs that demonstrate the issue.",
    )
    supporting_critique_ids: list[str] = Field(
        default_factory=list,
        description="Supplied critique IDs that demonstrate the issue.",
    )
    related_entities: list[str] = Field(
        default_factory=list,
        description="Exact supplied diagnosis/procedure names needed to scope the observation.",
    )


class ModuleObservationCard(BaseModel):
    """Case-linked module observation retained for cross-case module evolution."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(description="CaseCard that produced this observation.")
    module: EvolvableModule = Field(description="Observed pipeline module.")
    behavior_category: ModuleBehaviorCategory = Field(
        description="Stable module-behavior category used for cross-case support counting."
    )
    issue: str = Field(max_length=240, description="Material module behavior problem.")
    expected_impact: str = Field(max_length=240, description="Expected metric or safety impact.")
    affected_unit_ids: list[str] = Field(
        default_factory=list,
        description="Supplied unit IDs demonstrating this module behavior.",
    )
    supporting_critique_ids: list[str] = Field(
        default_factory=list,
        description="Supplied critique IDs demonstrating this module behavior.",
    )
    related_entities: list[str] = Field(
        default_factory=list,
        description="Exact diagnosis/procedure names needed to scope this observation.",
    )


class FailureAttributionOutput(BaseModel):
    """All attributable failures found in one completed labeled case."""

    model_config = ConfigDict(extra="forbid")

    failures: list[FailureAttributionItem] = Field(
        default_factory=list,
        description=(
            "Unit-specific failures covering every supplied medication-label gap. Auditor critiques "
            "are supporting evidence and should be linked only when unresolved or inappropriately patched."
        )
    )
    module_observations: list[ModuleObservationItem] = Field(
        default_factory=list,
        max_length=4,
        description=(
            "At most one high-impact behavior observation per module; omit minor, stylistic, "
            "or case-specific issues."
        ),
    )


class FailureCard(BaseModel):
    """Atomic, attributable failure event derived from a CaseCard."""

    model_config = ConfigDict(extra="forbid")

    failure_id: str = Field(description="Unique identifier for this failure card.")
    case_id: str = Field(description="Case card identifier from which this failure came.")
    affected_unit_id: str | None = Field(
        default=None,
        description="Problem unit affected by this failure, when applicable.",
    )
    anchor_diagnosis: str = Field(description="Anchor diagnosis used for failure bucketing.")
    related_diagnoses: list[str] = Field(
        default_factory=list,
        description="Diagnoses related to the failure.",
    )
    related_procedures: list[str] = Field(
        default_factory=list,
        description="Procedures related to the failure.",
    )
    effective_context: dict[str, Any] = Field(
        default_factory=dict,
        description="Context needed to understand the failure.",
    )
    failure_type: FailureType = Field(description="Attributed failure category.")
    target_key: str = Field(description="Candidate memory update target key.")
    observed_gap: str = Field(description="Observed recommendation or reasoning gap.")
    audit_critiques: list[AuditCritique] = Field(
        default_factory=list,
        description="Audit critiques associated with this failure.",
    )
    patch_actions: list[PatchAction] = Field(
        default_factory=list,
        description="Patch actions associated with this failure.",
    )
    evidence_refs: list[str] = Field(
        default_factory=list,
        description="Evidence references supporting the attribution.",
    )
    suggested_update_targets: list[str] = Field(
        default_factory=list,
        description="Suggested memory targets that could be updated after validation.",
    )


class MemoryMutation(BaseModel):
    """One explicit, materializable change to versioned long-term memory."""

    model_config = ConfigDict(extra="forbid")

    target_layer: MemoryLayer = Field(description="Formal memory layer to mutate.")
    action: MemoryMutationAction = Field(description="Mutation operation for the target layer.")
    target_key: str = Field(description="Diagnosis, procedure, drug-pair, or module memory key.")
    target_memory_ids: list[str] = Field(
        default_factory=list,
        description="Existing rule/template identifiers or candidate names affected by the mutation.",
    )
    entries: list[JsonEncodedObject] = Field(
        default_factory=list,
        description=(
            "Complete replacement or new formal memory entries for add/refine/split/merge. "
            "Each entry is a JSON-encoded object string."
        ),
    )
    metadata: JsonEncodedObject = Field(
        default_factory=dict,
        description="Runtime-maintained mutation metadata; the Backbone should normally leave this empty.",
    )
    rationale: str = Field(default="", max_length=500, description="Concise reason for this mutation.")


class RuleDemographicConditionDraft(BaseModel):
    """Strict-schema demographic condition authored by the Backbone."""

    model_config = ConfigDict(extra="forbid")

    field: str = Field(description="PatientState demographics field to inspect.")
    operator: Literal["eq", "ne", "in", "not_in", "gte", "lte"] = Field(
        description="Comparison operator applied to the demographic value."
    )
    value: str = Field(
        description=(
            "Reference value as text; use a JSON scalar or array string for numeric, "
            "boolean, or list values."
        )
    )


class ExperientialConditionsDraft(BaseModel):
    """Strict-schema applicability conditions for an experiential rule draft."""

    model_config = ConfigDict(extra="forbid")

    all_of: list[RuleEntityCondition] = Field(
        description="Entity conditions that must all be present."
    )
    any_of: list[RuleEntityCondition] = Field(
        description="Entity conditions of which at least one must be present."
    )
    none_of: list[RuleEntityCondition] = Field(
        description="Entity conditions that must all be absent."
    )
    unit_roles: list[
        Literal["primary", "comorbidity_coupled", "constraint", "background"]
    ] = Field(
        default_factory=list,
        description=(
            "Allowed supplied roles for the same problem unit satisfying the entity "
            "conditions; use an empty list when role does not qualify the rule."
        ),
    )
    demographics: list[RuleDemographicConditionDraft] = Field(
        description="Demographic comparisons that must all evaluate true."
    )
    clinical_factors: RuleClinicalFactors = Field(
        description=(
            "Coarse machine-checkable context. Use only stable abnormal-lab, allergy, and "
            "historical-medication names; omit case-specific values."
        )
    )


class ExperientialRuleDraft(BaseModel):
    """Clinical content of an experiential rule proposed by the Backbone."""

    model_config = ConfigDict(extra="forbid")

    conditions: ExperientialConditionsDraft = Field(
        description="Machine-checkable patient and entity conditions for the rule."
    )
    preference_action: PreferenceAction = Field(
        description="Medication preference operation applied when the conditions match."
    )
    source_regimen: list[str] = Field(
        description=(
            "One joint baseline regimen being avoided, down-ranked, or transformed by replace; "
            "empty for prefer/rank_up. In replace, overlap with target_regimen is retained. "
            "Alternatives require separate rules."
        )
    )
    target_regimen: list[str] = Field(
        description=(
            "One joint regimen being preferred, up-ranked, or produced by replace; empty for "
            "avoid/rank_down. In replace, overlap with source_regimen is retained and "
            "target-only drugs are added. Alternatives require separate rules."
        )
    )
    rationale: str = Field(
        max_length=200,
        description="Concise clinical reason for the conditioned preference.",
    )

    @model_validator(mode="after")
    def _validate_regimens(self) -> "ExperientialRuleDraft":
        if self.preference_action in {PreferenceAction.PREFER, PreferenceAction.RANK_UP}:
            valid = not self.source_regimen and bool(self.target_regimen)
        elif self.preference_action in {PreferenceAction.AVOID, PreferenceAction.RANK_DOWN}:
            valid = bool(self.source_regimen) and not self.target_regimen
        else:
            valid = bool(self.source_regimen) and bool(self.target_regimen)
        if not valid:
            raise ValueError(
                f"invalid source_regimen/target_regimen for {self.preference_action.value}"
            )
        for name, regimen in (
            ("source_regimen", self.source_regimen),
            ("target_regimen", self.target_regimen),
        ):
            normalized = {" ".join(drug.strip().casefold().split()) for drug in regimen}
            if any(not drug.strip() for drug in regimen) or len(normalized) != len(regimen):
                raise ValueError(f"{name} contains empty or duplicate medications")
        return self


class StrategicTemplateDraft(BaseModel):
    """Clinical reasoning content of a strategic template proposed by the Backbone."""

    model_config = ConfigDict(extra="forbid")

    anchor_diagnosis: str = Field(description="Diagnosis anchoring this reasoning workflow.")
    reasoning_steps: list[str] = Field(
        description="Ordered reasoning steps for medication decision making."
    )
    required_checks: list[str] = Field(
        description="Checks that must be completed before finalizing the unit decision."
    )
    tool_triggers: list[str] = Field(
        description="Situations in which external tools may resolve a decision-relevant uncertainty."
    )


class GeneralHeuristicDraft(BaseModel):
    """One broadly reusable module-level behavior heuristic."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        max_length=300,
        description=(
            "One complete standalone sentence (12-300 characters) that improves the "
            "target module without weakening its candidate, safety, or output contract."
        ),
    )


EntryT = TypeVar("EntryT", bound=BaseModel)


class MemoryMutationDraft(BaseModel, Generic[EntryT]):
    """Backbone-authored mutation content; runtime fields are added internally."""

    model_config = ConfigDict(extra="forbid")

    action: MemoryMutationAction = Field(description="Mutation operation for this group.")
    target_memory_ids: list[str] = Field(
        description=(
            "Existing memory identifiers affected by refine, split, merge, delete, or retire; "
            "use an empty list for a new entry."
        )
    )
    entries: list[EntryT] = Field(
        description=(
            "Complete layer-specific entries for add, refine, split, or merge; use an empty "
            "list for delete or retire."
        )
    )


class CandidateMutationDraft(MemoryMutationDraft[CandidateMedication]):
    """Candidate-layer mutation returned by the Backbone."""


class ExperientialMutationDraft(MemoryMutationDraft[ExperientialRuleDraft]):
    """Experiential-layer mutation returned by the Backbone."""

    memory_scope: ExperientialMemoryScope = Field(
        description=(
            "Memory owner to update: anchor_general for an anchor-only rule; "
            "anchor_joint_for_target when the target entity changes anchor treatment; "
            "target_general for the target entity's own rule; drug_pair only for an "
            "explicit drug-pair safety memory."
        )
    )


class StrategicMutationDraft(MemoryMutationDraft[StrategicTemplateDraft]):
    """Strategic-layer mutation returned by the Backbone."""


class GeneralHeuristicMutationDraft(MemoryMutationDraft[GeneralHeuristicDraft]):
    """General-heuristic mutation returned by the Backbone."""


MutationDraftT = TypeVar("MutationDraftT", bound=BaseModel)


class EvolutionGroupDecisionBase(BaseModel, Generic[MutationDraftT]):
    """One Backbone decision for a complete medication-decision group."""

    model_config = ConfigDict(extra="forbid")

    group_key: str = Field(description="EvolutionGroup key supplied in the prompt.")
    decision: Literal["propose", "defer", "no_change"] = Field(
        description="Whether this group warrants a memory update now."
    )
    rationale: str = Field(
        max_length=500,
        description="Concise clinical reasoning for the group decision.",
    )
    expected_effect: str = Field(
        max_length=300,
        description="Expected effect of the proposed update; empty when no update is proposed.",
    )
    mutation: MutationDraftT | None = Field(
        description=(
            "One atomic layer-specific mutation when decision is propose; null for defer or "
            "no_change. Split and merge may contain multiple complete entries."
        )
    )


class CandidateEvolutionGroupDecision(EvolutionGroupDecisionBase[CandidateMutationDraft]):
    """Decision for one candidate-memory EvolutionGroup."""


class ExperientialEvolutionGroupDecision(EvolutionGroupDecisionBase[ExperientialMutationDraft]):
    """Decision for one experiential-memory EvolutionGroup."""


class StrategicEvolutionGroupDecision(EvolutionGroupDecisionBase[StrategicMutationDraft]):
    """Decision for one strategic-memory EvolutionGroup."""


class GeneralHeuristicEvolutionGroupDecision(
    EvolutionGroupDecisionBase[GeneralHeuristicMutationDraft]
):
    """Decision for one general-heuristic EvolutionGroup."""


class CandidateEvolutionDecisionOutput(BaseModel):
    """Backbone output for candidate-memory EvolutionGroups."""

    model_config = ConfigDict(extra="forbid")
    decisions: list[CandidateEvolutionGroupDecision] = Field(
        description="Exactly one independent decision for each supplied EvolutionGroup."
    )


class ExperientialEvolutionDecisionOutput(BaseModel):
    """Backbone output for experiential-memory EvolutionGroups."""

    model_config = ConfigDict(extra="forbid")
    decisions: list[ExperientialEvolutionGroupDecision] = Field(
        description="Exactly one independent decision for each supplied EvolutionGroup."
    )


class StrategicEvolutionDecisionOutput(BaseModel):
    """Backbone output for strategic-memory EvolutionGroups."""

    model_config = ConfigDict(extra="forbid")
    decisions: list[StrategicEvolutionGroupDecision] = Field(
        description="Exactly one independent decision for each supplied EvolutionGroup."
    )


class GeneralHeuristicEvolutionDecisionOutput(BaseModel):
    """Backbone output for general-heuristic EvolutionGroups."""

    model_config = ConfigDict(extra="forbid")
    decisions: list[GeneralHeuristicEvolutionGroupDecision] = Field(
        description="Exactly one independent decision for each supplied EvolutionGroup."
    )


class MemoryUpdateProposal(BaseModel):
    """Proposed offline memory update awaiting validation and commit."""

    model_config = ConfigDict(extra="forbid")

    proposal_id: str = Field(description="Unique identifier for this proposal.")
    source_failure_ids: list[str] = Field(
        default_factory=list,
        description="Failure cards that motivated this proposal.",
    )
    source_case_ids: list[str] = Field(
        default_factory=list,
        description="Case cards represented by the source failure cards.",
    )
    target_layer: MemoryLayer = Field(description="Memory layer targeted by the proposal.")
    target_key: str = Field(description="Memory key targeted by the proposal.")
    action_type: ProposalActionType = Field(description="Type of proposed memory action.")
    rationale: str = Field(description="Rationale for the proposed update.")
    proposed_payload: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON-serializable proposed memory payload.",
    )
    expected_effect: str = Field(description="Expected benefit of the proposed update.")
    validation_requirements: list[str] = Field(
        default_factory=list,
        description="Validation checks required before commit.",
    )
    mutation: MemoryMutation | None = Field(
        default=None,
        description="Explicit memory mutation to materialize after validation.",
    )
    status: ProposalStatus = Field(
        default=ProposalStatus.PROPOSED,
        description="Lifecycle status of this proposal.",
    )


class ProposalValidationResult(BaseModel):
    """Validation result for a memory update proposal."""

    model_config = ConfigDict(extra="forbid")

    proposal_id: str = Field(description="Proposal identifier being validated.")
    passed: bool = Field(description="Whether validation passed.")
    safety_risk: bool = Field(description="Whether the proposal has safety risk.")
    validator_name: str = Field(
        default="structural",
        description="Validator implementation that produced this result.",
    )
    reasons: list[str] = Field(
        default_factory=list,
        description="Validation reasons or rejection notes.",
    )


class MemoryCommitRecord(BaseModel):
    """Changelog record for a committed memory update proposal."""

    model_config = ConfigDict(extra="forbid")

    proposal_id: str = Field(description="Committed proposal identifier.")
    target_layer: MemoryLayer = Field(description="Memory layer affected by the commit.")
    target_key: str = Field(description="Memory target key affected by the commit.")
    action_type: ProposalActionType = Field(description="Committed proposal action type.")
    source_failure_ids: list[str] = Field(
        default_factory=list,
        description="Failure card identifiers supporting the commit.",
    )
    source_case_ids: list[str] = Field(
        default_factory=list,
        description="Case card identifiers represented by the commit.",
    )
    payload: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON-serializable committed payload.",
    )
    mutation: MemoryMutation | None = Field(
        default=None,
        description="Formal memory mutation associated with this commit.",
    )
