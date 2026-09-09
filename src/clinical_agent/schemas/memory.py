from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PreferenceAction(str, Enum):
    PREFER = "prefer"
    AVOID = "avoid"
    REPLACE = "replace"
    RANK_UP = "rank_up"
    RANK_DOWN = "rank_down"


class RuleStatus(str, Enum):
    ACTIVE = "active"
    SPLIT = "split"
    RETIRED = "retired"


class RuleEvidenceTier(str, Enum):
    """How much independent labeled support backs one experiential rule."""

    ROBUST = "robust"
    TENTATIVE = "tentative"


class CandidateMedication(BaseModel):
    """Medication candidate name from candidate-layer memory."""

    model_config = ConfigDict(extra="forbid")

    drug_name: str = Field(description="Medication name as stored or retrieved.")


class PatientConditionedMedicationReference(BaseModel):
    """Case-specific medication label attribution used only by replay experiments."""

    model_config = ConfigDict(extra="forbid")

    drug_name: str = Field(description="Exact medication label from the bootstrap case analysis.")
    supporting_entities: list[str] = Field(
        default_factory=list,
        description="Current-visit diagnosis/procedure entities supporting this unit assignment.",
    )
    attribution_confidence: Literal["low", "medium", "high"] = Field(
        description="Highest bootstrap attribution confidence within this problem unit.",
    )


class RuleEntityCondition(BaseModel):
    """Diagnosis or procedure condition required by an experiential rule."""

    model_config = ConfigDict(extra="forbid")

    entity_type: Literal["diagnosis", "procedure"] = Field(
        description="Clinical entity category used for matching."
    )
    name: str = Field(description="Exact clinical entity name stored in memory.")


class RuleDemographicCondition(BaseModel):
    """Structured demographic comparison required by an experiential rule."""

    model_config = ConfigDict(extra="forbid")

    field: str = Field(description="PatientState demographics field to inspect.")
    operator: Literal["eq", "ne", "in", "not_in", "gte", "lte"] = Field(
        description="Comparison operator applied to the demographic value."
    )
    value: Any = Field(description="Reference value used by the comparison operator.")


class RuleClinicalFactors(BaseModel):
    """Coarse, machine-checkable clinical context for an experiential rule."""

    model_config = ConfigDict(extra="forbid")

    abnormal_labs: list[str] = Field(
        default_factory=list,
        description="Abnormal lab item names that must be present; exact values are not matched.",
    )
    allergies: list[str] = Field(
        default_factory=list,
        description="Allergy substance names that must be present in the explicit allergy field.",
    )
    historical_medications: list[str] = Field(
        default_factory=list,
        description="Medication names that must occur in a prior visit.",
    )


class ExperientialConditions(BaseModel):
    """Machine-checkable applicability conditions for an experiential rule."""

    model_config = ConfigDict(extra="forbid")

    all_of: list[RuleEntityCondition] = Field(
        default_factory=list,
        description="Entity conditions that must all be present.",
    )
    any_of: list[RuleEntityCondition] = Field(
        default_factory=list,
        description="Entity conditions of which at least one must be present.",
    )
    none_of: list[RuleEntityCondition] = Field(
        default_factory=list,
        description="Entity conditions that must all be absent.",
    )
    unit_roles: list[
        Literal["primary", "comorbidity_coupled", "constraint", "background"]
    ] = Field(
        default_factory=list,
        description=(
            "Allowed functional roles for the same problem unit that satisfies the "
            "entity conditions; empty means any role."
        ),
    )
    demographics: list[RuleDemographicCondition] = Field(
        default_factory=list,
        description="Demographic comparisons that must all evaluate true.",
    )
    clinical_factors: RuleClinicalFactors = Field(
        default_factory=RuleClinicalFactors,
        description="Coarse lab, allergy, and medication-history conditions that must all match.",
    )


class ExperientialRule(BaseModel):
    """Conditioned, updateable clinical preference rule."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(description="Unique identifier for the experiential rule.")
    conditions: ExperientialConditions = Field(
        default_factory=ExperientialConditions,
        description="Structured conditions that must match before the rule is retrieved.",
    )
    preference_action: PreferenceAction = Field(description="Preference operation expressed by the rule.")
    source_regimen: list[str] = Field(
        default_factory=list,
        description=(
            "Medication regimen being avoided, down-ranked, or transformed by replace. For replace, "
            "medications also present in target_regimen are retained; source-only medications are removed. "
            "The list is one joint regimen, not alternatives."
        ),
    )
    target_regimen: list[str] = Field(
        default_factory=list,
        description=(
            "Medication regimen being preferred, up-ranked, or produced by replace. For replace, "
            "medications also present in source_regimen are retained; target-only medications are added. "
            "The list is one joint regimen, not alternatives."
        ),
    )
    eligible_count: int = Field(
        default=0,
        ge=0,
        description="Number of cases satisfying all rule conditions.",
    )
    support_count: int = Field(
        default=0,
        ge=0,
        description="Number of supporting cases for this rule.",
    )
    contradiction_count: int = Field(
        default=0,
        ge=0,
        description="Number of eligible cases contradicting this rule.",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="support_count / eligible_count.",
    )
    evidence_tier: RuleEvidenceTier = Field(
        default=RuleEvidenceTier.ROBUST,
        description=(
            "Hidden evidence grade assigned by deterministic validation. Tentative rules "
            "are narrowly conditioned positive rules supported by one eligible case."
        ),
    )
    mean_jaccard_gain: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description=(
            "Hidden evaluator statistic: mean per-case Jaccard change when the rule "
            "is applied to eligible training predictions. It is never LLM-authored."
        ),
    )
    mean_f1_gain: float = Field(
        default=0.0,
        ge=-1.0,
        le=1.0,
        description=(
            "Hidden evaluator statistic: mean per-case F1 change when the rule is "
            "applied to eligible training predictions. It is never LLM-authored."
        ),
    )
    rationale: str = Field(
        default="",
        max_length=200,
        description="Concise human-readable reason for the rule.",
    )
    status: RuleStatus = Field(
        default=RuleStatus.ACTIVE,
        description="Lifecycle status of the rule.",
    )

    @model_validator(mode="before")
    @classmethod
    def _upgrade_legacy_drug_names(cls, value: Any) -> Any:
        if not isinstance(value, dict) or "drug_names" not in value:
            return value
        upgraded = dict(value)
        drugs = list(upgraded.pop("drug_names") or [])
        action = upgraded.get("preference_action")
        action_value = action.value if isinstance(action, PreferenceAction) else action
        if "source_regimen" not in upgraded and action_value in {
            PreferenceAction.AVOID.value,
            PreferenceAction.RANK_DOWN.value,
        }:
            upgraded["source_regimen"] = drugs
        if "target_regimen" not in upgraded and action_value in {
            PreferenceAction.PREFER.value,
            PreferenceAction.RANK_UP.value,
        }:
            upgraded["target_regimen"] = drugs
        if action_value == PreferenceAction.REPLACE.value:
            upgraded.setdefault("source_regimen", drugs[:1])
            upgraded.setdefault("target_regimen", drugs[1:])
        return upgraded

    @model_validator(mode="after")
    def _validate_regimens(self) -> "ExperientialRule":
        _validate_preference_regimens(
            self.preference_action,
            self.source_regimen,
            self.target_regimen,
        )
        return self

    @model_validator(mode="after")
    def _validate_statistics(self) -> "ExperientialRule":
        if self.support_count > self.eligible_count:
            raise ValueError("support_count cannot exceed eligible_count")
        if self.support_count + self.contradiction_count > self.eligible_count:
            raise ValueError("support_count + contradiction_count cannot exceed eligible_count")
        expected = self.support_count / self.eligible_count if self.eligible_count else 0.0
        if abs(self.confidence - expected) > 0.0001:
            raise ValueError("confidence must equal support_count / eligible_count")
        return self


def _validate_preference_regimens(
    action: PreferenceAction,
    source_regimen: list[str],
    target_regimen: list[str],
) -> None:
    if any(not str(drug).strip() for drug in [*source_regimen, *target_regimen]):
        raise ValueError("regimen medication names must be non-empty")
    if len({_normalize_regimen_drug(drug) for drug in source_regimen}) != len(source_regimen):
        raise ValueError("source_regimen contains duplicate medications")
    if len({_normalize_regimen_drug(drug) for drug in target_regimen}) != len(target_regimen):
        raise ValueError("target_regimen contains duplicate medications")
    if action in {PreferenceAction.PREFER, PreferenceAction.RANK_UP}:
        if source_regimen or not target_regimen:
            raise ValueError(f"{action.value} requires only target_regimen")
    elif action in {PreferenceAction.AVOID, PreferenceAction.RANK_DOWN}:
        if not source_regimen or target_regimen:
            raise ValueError(f"{action.value} requires only source_regimen")
    elif action == PreferenceAction.REPLACE:
        if not source_regimen or not target_regimen:
            raise ValueError("replace requires both source_regimen and target_regimen")


def _normalize_regimen_drug(value: str) -> str:
    return " ".join(str(value).strip().casefold().split())


class StrategicTemplate(BaseModel):
    """High-level reasoning template indexed by an anchor diagnosis."""

    model_config = ConfigDict(extra="forbid")

    strategy_id: str = Field(description="Unique identifier for the strategic template.")
    anchor_diagnosis: str = Field(description="Diagnosis anchoring this strategy.")
    reasoning_steps: list[str] = Field(
        default_factory=list,
        description="Ordered reasoning steps suggested by the strategy.",
    )
    required_checks: list[str] = Field(
        default_factory=list,
        description="Required checks before local medication decision making.",
    )
    tool_triggers: list[str] = Field(
        default_factory=list,
        description="Tool trigger hints associated with this strategy.",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence score for this strategic template.",
    )


class EntityMemoryBundle(BaseModel):
    """Memory retained with the clinical entity that indexed it."""

    model_config = ConfigDict(extra="forbid")

    entity_type: Literal["diagnosis", "procedure"] = Field(
        description="Type of clinical entity used as the memory lookup key."
    )
    entity_name: str = Field(description="Exact clinical entity name used as the memory lookup key.")
    role_in_unit: Literal["anchor_diagnosis", "related_diagnosis", "related_procedure"] = Field(
        description="Role of the indexed entity in the current problem unit."
    )
    candidate_entries: list[CandidateMedication] = Field(
        default_factory=list,
        description="Candidate medications generally associated with this entity.",
    )
    candidate_prevalence_tiers: dict[str, Literal["strong", "moderate"]] = Field(
        default_factory=dict,
        description=(
            "Runtime-only prevalence bands derived from hidden candidate statistics. "
            "Raw support and denominator values are not exposed to the Backbone."
        ),
    )
    candidate_prevalence: dict[str, float] = Field(
        default_factory=dict,
        description=(
            "Runtime-only smoothed prevalence by candidate medication. Raw support and "
            "denominator counts remain hidden from the Backbone."
        ),
    )
    general_experiential_rules: list[ExperientialRule] = Field(
        default_factory=list,
        description="Applicable rules that do not depend on another clinical entity.",
    )
    joint_experiential_rules: list[ExperientialRule] = Field(
        default_factory=list,
        description="Anchor rules whose additional entity conditions match this problem unit.",
    )
    strategic_templates: list[StrategicTemplate] = Field(
        default_factory=list,
        description="General reasoning templates indexed by this entity.",
    )


class MemoryBundle(BaseModel):
    """Memory retrieved for a single problem unit."""

    model_config = ConfigDict(extra="forbid")

    candidate_entries: list[CandidateMedication] = Field(
        default_factory=list,
        description="Candidate medication memory entries.",
    )
    experiential_rules: list[ExperientialRule] = Field(
        default_factory=list,
        description="Experiential clinical preference rules.",
    )
    strategic_templates: list[StrategicTemplate] = Field(
        default_factory=list,
        description="Strategic templates relevant to the unit.",
    )
    general_heuristics: list[str] = Field(
        default_factory=list,
        description="General cross-task heuristic reminders.",
    )
    entity_memories: list[EntityMemoryBundle] = Field(
        default_factory=list,
        description="Entity-indexed general memory and anchor-conditioned joint memory.",
    )
    patient_conditioned_replay_enabled: bool = Field(
        default=False,
        description="Whether this bundle belongs to the explicit known-label replay experiment.",
    )
    patient_conditioned_references: list[PatientConditionedMedicationReference] = Field(
        default_factory=list,
        description=(
            "Known-label, case-specific references populated only by the explicit bootstrap "
            "replay upper-bound experiment. Empty during ordinary inference."
        ),
    )
